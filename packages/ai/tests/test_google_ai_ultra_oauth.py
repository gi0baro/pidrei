"""Mirror of pi ai/test/google-ai-ultra-oauth.test.ts.

pi's `vi.stubGlobal("fetch")` is `stub_oauth_http`. Each login really starts the loopback callback server on a
free port, as in pi, and the flow closes it. pi builds the test credential's key with WebCrypto; here with
`cryptography`. The proof signature check is pidrei-only: pi gets raw R||S signatures from WebCrypto, pidrei
converts `cryptography`'s DER ones.
"""

import base64
import json
import re
from datetime import UTC, datetime
from urllib.parse import parse_qs, urlsplit

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

from pidrei_ai.auth.oauth.google_ai_ultra import create_google_ai_ultra_oauth
from pidrei_ai.auth.types import AuthInfoLink, GoogleAiUltraClient, OAuthCredential
from pidrei_utils.cancel import CancelToken

from .oauth_helpers import OAuthRequest, RecordingInteraction, json_response, stub_oauth_http, text_response


GOOGLE_AI_ULTRA_OAUTH = create_google_ai_ultra_oauth(
    GoogleAiUltraClient(client_id="app-client", client_secret="app-secret")
)
SERVER_DATE = "Wed, 25 Nov 2026 12:00:00 GMT"
SERVER_TIME = int(datetime(2026, 11, 25, 12, tzinfo=UTC).timestamp())
TOKENS = {"access_token": "new", "expires_in": 3599}


def base64url(value: int) -> str:
    return base64.urlsafe_b64encode(value.to_bytes(32, "big")).decode("ascii").rstrip("=")


def base64url_decode(segment: str) -> bytes:
    return base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))


def credential(**extra) -> OAuthCredential:
    numbers = ec.generate_private_key(ec.SECP256R1()).private_numbers()
    public = numbers.public_numbers
    dpop_key = {
        "kty": "EC",
        "crv": "P-256",
        "x": base64url(public.x),
        "y": base64url(public.y),
        "d": base64url(numbers.private_value),
    }
    return OAuthCredential(access="old", refresh="refresh-token", expires=0, extra={"dpopKey": dpop_key, **extra})


def proof_claims(request: OAuthRequest) -> dict:
    """The claims of the DPoP proof sent with a token request."""
    return json.loads(base64url_decode(request.headers["DPoP"].split(".")[1]))


def token_error(error: str, headers: dict[str, str]):
    return text_response(json.dumps({"error": error}), status=400, headers=headers)


def answer_in_turn(responses: list):
    def handler(_request: OAuthRequest):
        return responses.pop(0)

    return handler


async def login_with_pasted_url(build_url):
    """Run `login` with the user pasting a URL built from the sign-in link's `state`."""

    def prompt(_prompt) -> str:
        auth_url = interaction.events_of("auth_url")[0].url
        params = {name: values[0] for name, values in parse_qs(urlsplit(auth_url).query).items()}
        return build_url(params["redirect_uri"], params["state"])

    interaction = RecordingInteraction(prompt=prompt)
    return await GOOGLE_AI_ULTRA_OAUTH.login(interaction, None)


# Google AI Ultra plan sign-in with a pasted URL


@pytest.mark.tonio
async def test_rejects_a_url_without_the_sign_ins_state_before_exchanging_the_code():
    def handler(_request: OAuthRequest):
        raise AssertionError("fetch must not be called")

    with stub_oauth_http(handler) as calls:
        with pytest.raises(RuntimeError, match="State mismatch"):
            await login_with_pasted_url(lambda redirect_uri, _state: f"{redirect_uri}?code=4%2F0Aabc")
        with pytest.raises(RuntimeError, match="State mismatch"):
            await login_with_pasted_url(
                lambda redirect_uri, _state: f"{redirect_uri}?code=4%2F0Aabc&state=someone-else"
            )

    assert calls == []


@pytest.mark.tonio
async def test_exchanges_the_decoded_code_from_a_matching_url_with_the_apps_client():
    with (
        stub_oauth_http(lambda _request: token_error("invalid_grant", {})) as calls,
        pytest.raises(RuntimeError, match=re.escape("Google sign-in failed: 400 invalid_grant")),
    ):
        await login_with_pasted_url(lambda redirect_uri, state: f"{redirect_uri}?state={state}&code=4%2F0Aabc")

    sent = calls[0].form
    assert sent["code"] == "4/0Aabc"
    assert sent["client_id"] == "app-client"
    assert sent["client_secret"] == "app-secret"


# Google AI Ultra plan sign-in notice


@pytest.mark.tonio
async def test_shows_the_unpaid_services_terms_right_after_the_sign_in_link():
    interaction = RecordingInteraction(prompt=lambda _prompt: "http://127.0.0.1/oauth2callback?state=other")

    with pytest.raises(RuntimeError, match="State mismatch"):
        await GOOGLE_AI_ULTRA_OAUTH.login(interaction, None)

    assert [event.type for event in interaction.events[:2]] == ["auth_url", "info"]
    assert interaction.events_of("info")[0].links == [
        AuthInfoLink(label="Unpaid Services terms", url="https://ai.google.dev/gemini-api/terms#unpaid-services")
    ]


# Google AI Ultra plan token refresh


@pytest.mark.tonio
async def test_retries_once_with_googles_time_when_the_local_clock_is_ahead():
    responses = [
        token_error("invalid_dpop_proof", {"date": SERVER_DATE}),
        text_response(json.dumps(TOKENS), headers={"dpop-nonce": "n1"}),
    ]

    with stub_oauth_http(answer_in_turn(responses)) as calls:
        next_credential = await GOOGLE_AI_ULTRA_OAUTH.refresh(credential(), CancelToken())

    proofs = [proof_claims(call) for call in calls]
    assert len(proofs) == 2
    assert proofs[1]["iat"] == SERVER_TIME
    assert proofs[1]["jti"] != proofs[0]["jti"]
    assert next_credential.access == "new"
    assert next_credential.extra["dpopNonce"] == "n1"


@pytest.mark.tonio
async def test_handles_a_nonce_rejection_and_a_clock_rejection_in_one_refresh():
    responses = [
        token_error("use_dpop_nonce", {"dpop-nonce": "n1", "date": SERVER_DATE}),
        token_error("invalid_dpop_proof", {"date": SERVER_DATE}),
        json_response(TOKENS),
    ]

    with stub_oauth_http(answer_in_turn(responses)) as calls:
        next_credential = await GOOGLE_AI_ULTRA_OAUTH.refresh(credential(), CancelToken())

    proofs = [proof_claims(call) for call in calls]
    assert [proof.get("nonce") for proof in proofs] == [None, "n1", "n1"]
    assert proofs[2]["iat"] == SERVER_TIME
    assert next_credential.access == "new"


@pytest.mark.tonio
async def test_keeps_the_nonce_that_worked_when_the_successful_response_sends_none():
    responses = [token_error("use_dpop_nonce", {"dpop-nonce": "n2"}), json_response(TOKENS)]

    with stub_oauth_http(answer_in_turn(responses)):
        next_credential = await GOOGLE_AI_ULTRA_OAUTH.refresh(credential(dpopNonce="n1"), CancelToken())

    assert next_credential.extra["dpopNonce"] == "n2"


@pytest.mark.tonio
@pytest.mark.parametrize("error", ["invalid_grant", "unauthorized_client"])
async def test_asks_to_sign_in_again(error):
    with (
        stub_oauth_http(lambda _request: token_error(error, {})),
        pytest.raises(
            RuntimeError,
            match=re.escape("Your Google AI Ultra plan sign-in is no longer valid. Please sign in again."),
        ),
    ):
        await GOOGLE_AI_ULTRA_OAUTH.refresh(credential(), CancelToken())


@pytest.mark.tonio
async def test_gives_up_after_one_clock_retry():
    with (
        stub_oauth_http(lambda _request: token_error("invalid_dpop_proof", {"date": SERVER_DATE})) as calls,
        pytest.raises(RuntimeError, match=re.escape("Google token refresh failed: 400 invalid_dpop_proof")),
    ):
        await GOOGLE_AI_ULTRA_OAUTH.refresh(credential(), CancelToken())

    assert len(calls) == 2


@pytest.mark.tonio
async def test_signs_the_proof_with_the_stored_key_as_raw_r_and_s():
    stored = credential()
    with stub_oauth_http(lambda _request: json_response(TOKENS)) as calls:
        await GOOGLE_AI_ULTRA_OAUTH.refresh(stored, CancelToken())

    signing_input, _, signature = calls[0].headers["DPoP"].rpartition(".")
    header = json.loads(base64url_decode(signing_input.split(".")[0]))
    key = stored.extra["dpopKey"]
    assert header == {
        "typ": "dpop+jwt",
        "alg": "ES256",
        "jwk": {"kty": "EC", "crv": "P-256", "x": key["x"], "y": key["y"]},
    }
    raw = base64url_decode(signature)
    assert len(raw) == 64
    public_key = ec.EllipticCurvePublicNumbers(
        int.from_bytes(base64url_decode(key["x"])), int.from_bytes(base64url_decode(key["y"])), ec.SECP256R1()
    ).public_key()
    # Raises InvalidSignature when the signature is not the stored key's.
    public_key.verify(
        encode_dss_signature(int.from_bytes(raw[:32]), int.from_bytes(raw[32:])),
        signing_input.encode("ascii"),
        ec.ECDSA(hashes.SHA256()),
    )
