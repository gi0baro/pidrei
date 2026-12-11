"""Port of pi's Google AI Ultra plan sign-in (packages/ai/src/auth/oauth/google-ai-ultra.ts).

Google OAuth for a `Desktop app` client with a loopback redirect, PKCE, and DPoP (RFC 9449). Google binds the
refresh token to a key pair created on this machine; every call to the token endpoint carries a proof signed with
that key. Model calls use the access token as a plain Bearer token, without DPoP.

pi signs with WebCrypto; here the key pair and the ES256 signature come from `cryptography`, imported where they
are used (as `auth/google_adc.py` does), and run inline: a key costs about 11 µs and a signature about 61 µs.
The key pair and the latest `DPoP-Nonce` ride in the credential's `extra` (`dpopKey`, `dpopNonce`, pi's keys),
which the app's credential store writes to auth.json.
"""

import base64
import hashlib
import json
import math
import secrets
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

from pidrei_ai.auth.oauth import http as oauth_http
from pidrei_ai.auth.oauth.callback_server import (
    OAuthCallbackServer,
    start_oauth_callback_server,
    wait_for_callback_or_manual_input,
)
from pidrei_ai.auth.types import (
    AuthEvent,
    AuthInfoLink,
    GoogleAiUltraClient,
    LoginOptions,
    ModelAuth,
    OAuthAuth,
    OAuthCredential,
    ProviderAuthInteraction,
)
from pidrei_http.pkce import base64url_encode, generate_pkce
from pidrei_utils import clock
from pidrei_utils.cancel import CancelToken


__all__ = ["GoogleAiUltraClient", "create_google_ai_ultra_oauth"]

AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"  # noqa: S105 - an endpoint, not a secret
QUOTA_SCOPE = "https://www.googleapis.com/auth/generative-language.peruserquota"
SCOPES = f"openid email profile {QUOTA_SCOPE}"
CALLBACK_PATH = "/oauth2callback"
# Long enough to finish a plan upgrade checkout in the browser.
CALLBACK_TIMEOUT_MS = 10 * 60 * 1000
# pi: `AbortSignal.timeout(30_000)` on each token request.
TOKEN_TIMEOUT_MS = 30_000
SIGN_IN_AGAIN = "Your Google AI Ultra plan sign-in is no longer valid. Run /login to sign in again."
UNPAID_SERVICES_TERMS_URL = "https://ai.google.dev/gemini-api/terms#unpaid-services"

# The P-256 private key as stored in the credential: `kty`, `crv`, `x`, `y`, `d`. The DPoP header gets only the
# public fields `kty`, `crv`, `x`, `y`; WebCrypto also exports `ext` and `key_ops`, which Google rejects.
type EcPrivateJwk = dict[str, str]
_JWK_FIELDS = ("kty", "crv", "x", "y", "d")


@dataclass(slots=True, frozen=True)
class _TokenResult:
    status: int
    body: dict[str, Any]
    nonce: str | None
    # Google's clock in Unix seconds, from the `Date` header; used when our clock is off.
    server_time: int | None


def _random_token(byte_length: int) -> str:
    return base64url_encode(secrets.token_bytes(byte_length))


def _base64url_decode(segment: str) -> bytes:
    # Node's `Buffer.from(segment, "base64url")` takes the unpadded form.
    return base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))


def _int_to_base64url(value: int) -> str:
    return base64url_encode(value.to_bytes(32, "big"))


def _create_dpop_key() -> EcPrivateJwk:
    # Imported here, as in `auth/google_adc.py`: only this sign-in and Vertex's service-account credentials need
    # asymmetric signing.
    from cryptography.hazmat.primitives.asymmetric import ec

    numbers = ec.generate_private_key(ec.SECP256R1()).private_numbers()
    public = numbers.public_numbers
    return {
        "kty": "EC",
        "crv": "P-256",
        "x": _int_to_base64url(public.x),
        "y": _int_to_base64url(public.y),
        "d": _int_to_base64url(numbers.private_value),
    }


def _create_dpop_proof(key: EcPrivateJwk, claims: dict[str, Any]) -> str:
    """Sign a DPoP proof for the token endpoint. The ES256 signature is raw R||S (64 bytes), the format Google
    requires (WebCrypto's); DER signatures are rejected."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

    header = {"typ": "dpop+jwt", "alg": "ES256", "jwk": {name: key[name] for name in ("kty", "crv", "x", "y")}}
    rest = {name: value for name, value in claims.items() if name != "iat"}
    iat = claims.get("iat")
    payload = {**rest, "htm": "POST", "htu": TOKEN_URL, "iat": iat if iat is not None else clock.now_ms() // 1000}
    signing_input = ".".join(
        base64url_encode(json.dumps(part, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        for part in (header, payload)
    )
    # pi imports the whole JWK, which checks that the public point belongs to the private value.
    curve = ec.SECP256R1()
    public = ec.EllipticCurvePublicNumbers(
        int.from_bytes(_base64url_decode(key["x"])), int.from_bytes(_base64url_decode(key["y"])), curve
    )
    private_key = ec.EllipticCurvePrivateNumbers(int.from_bytes(_base64url_decode(key["d"])), public).private_key()
    r, s = decode_dss_signature(private_key.sign(signing_input.encode("utf-8"), ec.ECDSA(hashes.SHA256())))
    return f"{signing_input}.{base64url_encode(r.to_bytes(32, 'big') + s.to_bytes(32, 'big'))}"


def _server_time(date: str | None) -> int | None:
    # pi: `Date.parse(response.headers.get("date") ?? "")`, NaN when absent or unparseable.
    if date is None:
        return None
    try:
        parsed = parsedate_to_datetime(date)
    except TypeError, ValueError:
        return None
    return math.floor(parsed.timestamp())


async def _post_token(
    client: GoogleAiUltraClient, params: dict[str, str], dpop: str, cancel: CancelToken
) -> _TokenResult:
    response = await oauth_http.request(
        TOKEN_URL,
        headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json", "DPoP": dpop},
        form={**params, "client_id": client.client_id, "client_secret": client.client_secret},
        timeout_ms=TOKEN_TIMEOUT_MS,
        cancel=cancel,
    )
    text = response.text
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = {"error": f"HTTP {response.status}", "error_description": text}
    return _TokenResult(
        status=response.status,
        # A JSON value that is no object carries none of the token fields.
        body=parsed if isinstance(parsed, dict) else {},
        nonce=response.headers.get("dpop-nonce"),
        server_time=_server_time(response.headers.get("date")),
    )


def _describe_token_error(prefix: str, status: int, body: dict[str, Any]) -> RuntimeError:
    error = body.get("error")
    description = body.get("error_description")
    # pi's `??`: an absent field leaves its space in place.
    text = f"{prefix}: {status} {error if error is not None else ''} {description if description is not None else ''}"
    return RuntimeError(text.strip())


def _check_id_token(id_token: str | None, nonce: str, client_id: str) -> None:
    """Check the ID token's issuer, audience, expiry and nonce, as Google's docs require."""
    if not id_token:
        raise RuntimeError("Google sign-in returned no ID token")
    # The token comes straight from Google's token endpoint over TLS, so the claims are read without
    # verifying the signature (OpenID Connect Core 3.1.3.7).
    segments = id_token.split(".")
    claims = json.loads(_base64url_decode(segments[1] if len(segments) > 1 else "").decode("utf-8", "replace"))
    claims = claims if isinstance(claims, dict) else {}
    issuer_ok = claims.get("iss") in ("https://accounts.google.com", "accounts.google.com")
    exp = claims.get("exp")
    exp = exp if exp is not None else 0
    not_expired = isinstance(exp, int | float) and not isinstance(exp, bool) and exp * 1000 > clock.now_ms() - 60_000
    if not issuer_ok or claims.get("aud") != client_id or claims.get("nonce") != nonce or not not_expired:
        raise RuntimeError("Google sign-in returned an ID token that failed validation")


@dataclass(slots=True, frozen=True)
class _SignInSession:
    verifier: str
    nonce: str
    dpop_key: EcPrivateJwk
    redirect_uri: str


async def _login(client: GoogleAiUltraClient, interaction: ProviderAuthInteraction) -> OAuthCredential:
    pkce = generate_pkce()
    state = _random_token(32)
    nonce = _random_token(32)
    dpop_key = _create_dpop_key()
    callback: OAuthCallbackServer[OAuthCredential]

    def finish(code: str):
        # Runs only for a request carrying this sign-in's `state`, which reaches the browser in the sign-in link,
        # published after `callback` is assigned (pi relies on the same order).
        return _finish_sign_in(
            client,
            code,
            _SignInSession(verifier=pkce.verifier, nonce=nonce, dpop_key=dpop_key, redirect_uri=callback.redirect_uri),
            interaction,
        )

    # Loopback only, on a free port: Desktop app clients accept any port, and 0.0.0.0 is not allowed.
    callback = await start_oauth_callback_server(
        provider_name="Google AI Ultra plan",
        host="127.0.0.1",
        port=0,
        path=CALLBACK_PATH,
        state=state,
        # Finishing inside the callback lets the browser page show a failed exchange or check instead of "Signed in".
        complete=finish,
        cancel=interaction.cancel,
        timeout_ms=CALLBACK_TIMEOUT_MS,
    )

    try:
        params = urlencode(
            {
                "client_id": client.client_id,
                "redirect_uri": callback.redirect_uri,
                "response_type": "code",
                "scope": SCOPES,
                "code_challenge": pkce.challenge,
                "code_challenge_method": "S256",
                "state": state,
                "nonce": nonce,
            }
        )
        interaction.notify(AuthEvent(type="auth_url", url=f"{AUTHORIZE_URL}?{params}"))
        # Google's branding rules ask for this notice at sign-in. It comes after the link because clients may clear
        # earlier output when they show the link.
        interaction.notify(
            AuthEvent(
                type="info",
                message=(
                    "Requests on the Google AI Ultra plan follow Google's Unpaid Services terms: "
                    "Google may log and review prompts and responses."
                ),
                links=[AuthInfoLink(label="Unpaid Services terms", url=UNPAID_SERVICES_TERMS_URL)],
            )
        )

        result = await wait_for_callback_or_manual_input(
            interaction,
            callback,
            message=(
                "Continue with Google in your browser. If the browser is on another machine, "
                "paste the final URL from its address bar here:"
            ),
            placeholder=callback.redirect_uri,
        )
        if result.type == "callback":
            return result.value

        # The URL the browser was sent to after consent (Google's remote-host "Option B"); a matching `state` proves
        # it belongs to this sign-in.
        try:
            url = urlsplit(result.input.strip())
        except ValueError:
            url = None
        # pi's `new URL(...)` rejects input that is not an absolute URL.
        if url is None or not url.scheme:
            raise RuntimeError("Invalid URL")
        query = parse_qs(url.query, keep_blank_values=True)

        def param(name: str) -> str | None:
            # `URLSearchParams.get`: the first value, or null.
            values = query.get(name)
            return values[0] if values else None

        if param("state") != state:
            raise RuntimeError("Sign-in state mismatch")
        error = param("error")
        if error == "access_denied":
            raise RuntimeError("Sign-in was canceled")
        if error:
            raise RuntimeError(f"Google sign-in failed: {error}")
        code = param("code")
        if not code:
            raise RuntimeError("Missing authorization code")
        return await finish(code)
    finally:
        callback.close()


async def _finish_sign_in(
    client: GoogleAiUltraClient, code: str, session: _SignInSession, interaction: ProviderAuthInteraction
) -> OAuthCredential:
    """Exchange the authorization code for tokens, check the result, and build the credential."""
    interaction.notify(AuthEvent(type="progress", message="Finishing sign-in..."))
    # The code-exchange proof uses the code's hash as jti; a random jti fails and burns the single-use code.
    jti = base64url_encode(hashlib.sha256(code.encode("utf-8")).digest())
    # The exchange also returns a `DPoP-Nonce`, but refreshes use a separate nonce, so it is not kept.
    result = await _post_token(
        client,
        {
            "grant_type": "authorization_code",
            "code": code,
            "code_verifier": session.verifier,
            "redirect_uri": session.redirect_uri,
        },
        _create_dpop_proof(session.dpop_key, {"jti": jti}),
        interaction.cancel,
    )
    body = result.body
    if result.status != 200 or not body.get("access_token") or not body.get("refresh_token"):
        raise _describe_token_error("Google sign-in failed", result.status, body)
    scope = body.get("scope")
    if QUOTA_SCOPE not in (scope if scope is not None else "").split(" "):
        raise RuntimeError("Google did not grant access to the Google AI Ultra plan. Try signing in again.")
    _check_id_token(body.get("id_token"), session.nonce, client.client_id)
    return OAuthCredential(
        access=body["access_token"],
        refresh=body["refresh_token"],
        expires=_access_expiry(body),
        extra={"dpopKey": session.dpop_key},
    )


async def _refresh(client: GoogleAiUltraClient, credential: OAuthCredential, cancel: CancelToken) -> OAuthCredential:
    dpop_key = _read_dpop_key(credential)
    proof: dict[str, Any] = {}
    stored_nonce = credential.extra.get("dpopNonce")
    if isinstance(stored_nonce, str):
        proof["nonce"] = stored_nonce
    result = await _post_refresh(client, credential.refresh, dpop_key, proof, cancel)
    # Two rejections are fixed by retrying once each, in either order. A stale nonce (and none at all after sign-in)
    # gets `use_dpop_nonce` with a fresh nonce. A clock more than 10 s ahead of Google's gets `invalid_dpop_proof`;
    # the retry takes the proof time from the response's `Date` header.
    for _retry in range(2):
        error = result.body.get("error")
        if error == "use_dpop_nonce" and result.nonce and proof.get("nonce") != result.nonce:
            proof["nonce"] = result.nonce
        elif error == "invalid_dpop_proof" and "iat" not in proof and result.server_time:
            proof["iat"] = result.server_time
        else:
            break
        result = await _post_refresh(client, credential.refresh, dpop_key, proof, cancel)
    body = result.body
    if result.status != 200 or not body.get("access_token"):
        # Google's docs name these two as final: the grant expired (7 days) or was revoked, or the client is no longer
        # allowed for this token.
        if body.get("error") in ("invalid_grant", "unauthorized_client"):
            raise RuntimeError(SIGN_IN_AGAIN)
        raise _describe_token_error("Google token refresh failed", result.status, body)
    # Keep Google's newest nonce, else the one this request just used successfully.
    dpop_nonce = result.nonce if result.nonce is not None else proof.get("nonce")
    return OAuthCredential(
        refresh=credential.refresh,
        access=body["access_token"],
        expires=_access_expiry(body),
        # pi: `...(dpopNonce && { dpopNonce })`; an empty nonce keeps the stored one.
        extra={**credential.extra, **({"dpopNonce": dpop_nonce} if dpop_nonce else {})},
    )


def _read_dpop_key(credential: OAuthCredential) -> EcPrivateJwk:
    """The DPoP key from a stored credential. auth.json is read from disk, so its shape is checked here."""
    key = credential.extra.get("dpopKey")
    if not isinstance(key, dict) or not all(isinstance(key.get(name), str) for name in _JWK_FIELDS):
        raise RuntimeError(SIGN_IN_AGAIN)
    return key


def _post_refresh(
    client: GoogleAiUltraClient,
    refresh_token: str,
    dpop_key: EcPrivateJwk,
    claims: dict[str, Any],
    cancel: CancelToken,
):
    proof = _create_dpop_proof(dpop_key, {"jti": _random_token(24), **claims})
    return _post_token(client, {"grant_type": "refresh_token", "refresh_token": refresh_token}, proof, cancel)


def _access_expiry(body: dict[str, Any]) -> int:
    """When the access token really expires. pidrei refreshes 5 minutes before that (`auth/resolve.py`), which is
    what Google's docs ask for."""
    expires_in = body.get("expires_in")
    return int(clock.now_ms() + (expires_in if expires_in is not None else 3599) * 1000)


def create_google_ai_ultra_oauth(client: GoogleAiUltraClient) -> OAuthAuth:
    """The Google AI Ultra plan sign-in for the app's own Google client."""

    def login(interaction: ProviderAuthInteraction, options: LoginOptions | None = None):
        return _login(client, interaction)

    def refresh(credential: OAuthCredential, cancel: CancelToken):
        return _refresh(client, credential, cancel)

    async def to_auth(credential: OAuthCredential) -> ModelAuth:
        return ModelAuth(headers={"Authorization": f"Bearer {credential.access}"})

    return OAuthAuth(
        name="Google AI Ultra plan",
        is_subscription=True,
        login_label="Sign in with Google (AI Ultra)",
        signed_in_label="Google AI Ultra plan connected",
        login=login,
        refresh=refresh,
        to_auth=to_auth,
    )
