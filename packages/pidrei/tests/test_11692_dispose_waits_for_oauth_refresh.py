"""Mirror of pi's suite/regressions/11692-dispose-waits-for-oauth-refresh.test.ts.

pi's deferreds become `tonio.Event`s. pi waits one macrotask and asserts dispose has not
returned; here the token response is released only once dispose has reached the
credential settlement (the current runtime's `settle_credential_writes`, wrapped to
signal it), and the assertion is that the rotated token was saved when dispose returned.
`register_native_provider` requests a detached full refresh, drained first (spec §3).
"""

import json
import threading
from types import SimpleNamespace

import pytest
import tonio.colored as tonio
from tonio.colored import fs

import pidrei.modes.interactive.interactive_mode as interactive_mode_module
from pidrei.core.agent_session_runtime import AgentSessionRuntime, CreateAgentSessionRuntimeResult
from pidrei.core.agent_session_services import (
    AgentSessionServices,
    CreateAgentSessionFromServicesOptions,
    create_agent_session_from_services,
)
from pidrei.core.auth_storage import AuthStorage
from pidrei.core.model_runtime import ModelRuntime
from pidrei.core.session_manager import SessionManager
from pidrei.modes.interactive.interactive_mode import InteractiveMode
from pidrei_ai.auth.types import ModelAuth, OAuthAuth, OAuthCredential, ProviderAuth
from pidrei_ai.registry import ModelsRefreshOptions
from pidrei_ai.types import Model, ModelCost
from pidrei_utils import clock
from pidrei_utils.cancel import AbortError, CancelToken

from .harness import create_harness


PROVIDER_ID = "rotating-oauth"

MODEL = Model(
    id="model",
    name="Model",
    api="openai-completions",
    provider=PROVIDER_ID,
    base_url="https://example.test/v1",
    reasoning=False,
    input=["text"],
    cost=ModelCost(),
    context_window=1000,
    max_tokens=100,
)

NETWORK_REFRESH = ModelsRefreshOptions(allow_network=True, providers=[PROVIDER_ID])


@pytest.fixture
def harnesses(request):
    created: list = []
    request.addfinalizer(lambda: [harness.cleanup() for harness in created])
    return created


async def _wait(event: tonio.Event, what: str) -> None:
    await event.wait(5)
    assert event.is_set(), what


class _RotatingOAuthProvider:
    def __init__(self, refresh):
        self.id = PROVIDER_ID
        self.name = PROVIDER_ID
        self.base_url = None
        self.headers = None
        self.filter_models = None
        self.chat_apis = self.image_apis = self.classifier_apis = None
        self.refresh_models_auth = None

        async def login(_interaction, _options=None):
            raise Exception("unused")

        async def to_auth(credential):
            return ModelAuth(api_key=credential.access)

        self.auth = ProviderAuth(oauth=OAuthAuth(name="OAuth", login=login, refresh=refresh, to_auth=to_auth))

    @property
    def has_dynamic_models(self) -> bool:
        return True

    def get_models(self):
        return [MODEL]

    async def refresh_models(self, _context):
        # A catalog refresh that needs the credential, as for an extension provider, resolves (and so
        # refreshes) an expired one.
        pass

    def stream(self, model, context, options=None):
        raise RuntimeError("unused")

    def stream_simple(self, model, context, options=None):
        raise RuntimeError("unused")


class _RotatingLogin:
    """An expired login in an auth.json file and a token endpoint whose response the test releases. A
    file, not the in-memory store: reads of the in-memory store wait for a write in progress, so a new
    session would wait for the old refresh, which the file store does not do."""

    def __init__(self, auth_path: str):
        self._auth_path = auth_path
        self.refresh_started = tonio.Event()
        self.response = tonio.Event()
        self.refresh_count = 0

    def __await__(self):
        return self._start().__await__()

    async def _start(self) -> _RotatingLogin:
        expired = {
            "type": "oauth",
            "access": "old-access",
            "refresh": "old-refresh",
            "expires": int(clock.now_ms()) - 1000,
        }
        await fs.Path(self._auth_path).write_text(json.dumps({PROVIDER_ID: expired}))
        self.credentials = await AuthStorage(self._auth_path)

        async def refresh(_credential, _cancel):
            # The token endpoint has already spent "old-refresh" when this request is in flight.
            self.refresh_count += 1
            self.refresh_started.set()
            await self.response.wait()
            return OAuthCredential(access="new-access", refresh="new-refresh", expires=int(clock.now_ms()) + 3_600_000)

        self.provider = _RotatingOAuthProvider(refresh)
        return self

    async def tokens(self) -> tuple[str, str]:
        credential = await self.credentials.read(PROVIDER_ID)
        return credential.access, credential.refresh


async def _create_model_runtime(login: _RotatingLogin) -> ModelRuntime:
    model_runtime = await ModelRuntime(credentials=login.credentials, models_path=None, allow_model_network=False)
    model_runtime.register_native_provider(login.provider)
    await model_runtime.refresh(ModelsRefreshOptions(allow_network=False))
    return model_runtime


async def _create_session_runtime(harnesses, model_runtime: ModelRuntime, next_model_runtime) -> AgentSessionRuntime:
    """A session runtime whose sessions run on their services' model runtime, as in the app. The first
    session gets `model_runtime`; each replacement gets the one `next_model_runtime` returns."""
    harness = await create_harness()
    harnesses.append(harness)

    def services_for(runtime: ModelRuntime) -> AgentSessionServices:
        return AgentSessionServices(
            cwd=harness.temp_dir,
            agent_dir=harness.temp_dir,
            model_runtime=runtime,
            settings_manager=harness.settings_manager,
            resource_loader=harness.session.resource_loader,
        )

    async def factory(*, session_manager, session_start_event=None, **_kwargs):
        services = services_for(await next_model_runtime())
        created = await create_agent_session_from_services(
            CreateAgentSessionFromServicesOptions(
                services=services,
                session_manager=session_manager,
                session_start_event=session_start_event,
                no_tools="all",
            )
        )
        return CreateAgentSessionRuntimeResult(session=created.session, services=services)

    services = services_for(model_runtime)
    created = await create_agent_session_from_services(
        CreateAgentSessionFromServicesOptions(
            services=services, session_manager=SessionManager.in_memory(), no_tools="all"
        )
    )
    return AgentSessionRuntime(created.session, services, factory)


async def _create_replacing_session_runtime(
    harnesses, login: _RotatingLogin
) -> tuple[AgentSessionRuntime, ModelRuntime]:
    """Every replacement gets a new model runtime on the same credentials, as in the app itself."""
    model_runtime = await _create_model_runtime(login)
    runtime = await _create_session_runtime(harnesses, model_runtime, lambda: _create_model_runtime(login))
    return runtime, model_runtime


async def _dispose_while_the_response_is_held(runtime: AgentSessionRuntime, login: _RotatingLogin) -> None:
    """Dispose, release the token response once dispose waits for credential writes, and check that the
    rotated token was saved by the time dispose returned."""
    settling = tonio.Event()
    model_runtime = runtime.services.model_runtime
    settle_credential_writes = model_runtime.settle_credential_writes

    def signalling_settle():
        settling.set()
        return settle_credential_writes()

    model_runtime.settle_credential_writes = signalling_settle
    when_disposed: list = []

    async def dispose() -> None:
        await runtime.dispose()
        when_disposed.append((login.response.is_set(), await login.tokens()))

    disposing = tonio.spawn(dispose())
    try:
        await _wait(settling, "dispose never waited for credential writes")
    finally:
        login.response.set()
    await disposing
    assert when_disposed == [(True, ("new-access", "new-refresh"))]


@pytest.mark.tonio
async def test_dispose_waits_until_the_rotated_token_from_a_background_catalog_refresh_is_saved(harnesses, tmp_path):
    login = await _RotatingLogin(str(tmp_path / "auth.json"))
    runtime, model_runtime = await _create_replacing_session_runtime(harnesses, login)

    # The RPC startup catalog refresh runs in the background and is not awaited by shutdown.
    catalog_refresh = tonio.spawn(model_runtime.refresh(NETWORK_REFRESH))
    await _wait(login.refresh_started, "the catalog refresh never refreshed the credential")

    await _dispose_while_the_response_is_held(runtime, login)
    await catalog_refresh


@pytest.mark.tonio
async def test_dispose_waits_for_a_refresh_started_on_a_model_runtime_that_session_replacements_retired(
    harnesses, tmp_path
):
    login = await _RotatingLogin(str(tmp_path / "auth.json"))
    runtime, model_runtime = await _create_replacing_session_runtime(harnesses, login)

    catalog_refresh = tonio.spawn(model_runtime.refresh(NETWORK_REFRESH))
    await _wait(login.refresh_started, "the catalog refresh never refreshed the credential")

    # The token response is still held back, so these return without waiting for the old refresh.
    try:
        assert await runtime.new_session() == {"cancelled": False}
        assert await runtime.new_session() == {"cancelled": False}
        assert runtime.session.model_runtime is not model_runtime
        # pidrei-only: the second replacement kept the write the first one recorded.
        assert len(runtime._retired_credential_writes) == 1
    except BaseException:
        login.response.set()
        raise

    await _dispose_while_the_response_is_held(runtime, login)
    assert login.refresh_count == 1
    await catalog_refresh


@pytest.mark.tonio
async def test_a_retired_model_runtime_starts_no_new_oauth_refresh(harnesses, tmp_path):
    login = await _RotatingLogin(str(tmp_path / "auth.json"))
    login.response.set()
    runtime, model_runtime = await _create_replacing_session_runtime(harnesses, login)

    await runtime.new_session()
    # A background catalog refresh or a stale reference reaching the old runtime after the replacement.
    refresh_result = await model_runtime.refresh(NETWORK_REFRESH)
    with pytest.raises(AbortError):
        await model_runtime.get_auth(PROVIDER_ID)
    # pidrei-only: a request resolves its auth through the model path, not through `get_auth(provider_id)`.
    with pytest.raises(AbortError):
        await model_runtime.get_auth(MODEL)
    await runtime.dispose()

    assert refresh_result.aborted is True
    assert login.refresh_count == 0
    assert await login.tokens() == ("old-access", "old-refresh")


@pytest.mark.tonio
async def test_a_refresh_waiting_for_the_auth_json_lock_when_its_model_runtime_retires_sends_no_token_request(
    harnesses, tmp_path
):
    login = await _RotatingLogin(str(tmp_path / "auth.json"))
    login.response.set()
    runtime, model_runtime = await _create_replacing_session_runtime(harnesses, login)
    lock_released = tonio.Event()
    lock_held = tonio.Event()

    # Another writer (another pidrei process, a login) holds the lock.
    async def hold(_current):
        lock_held.set()
        await lock_released.wait()

    modify = login.credentials.modify
    holder = tonio.spawn(modify(PROVIDER_ID, hold))
    waiting = tonio.Event()

    def signalling_modify(*args):
        waiting.set()
        return modify(*args)

    outcome: list = []

    async def get_auth() -> None:
        try:
            outcome.append(await model_runtime.get_auth(PROVIDER_ID))
        except AbortError as error:
            outcome.append(error)

    try:
        await _wait(lock_held, "the other writer never got the lock")
        login.credentials.modify = signalling_modify
        auth = tonio.spawn(get_auth())
        await _wait(waiting, "the auth resolution never asked for the lock")
        await runtime.new_session()
    finally:
        lock_released.set()
    await holder

    await auth
    assert len(outcome) == 1 and isinstance(outcome[0], AbortError)
    await runtime.dispose()
    assert login.refresh_count == 0
    assert await login.tokens() == ("old-access", "old-refresh")


@pytest.mark.tonio
async def test_a_model_runtime_shared_by_every_session_stays_usable_after_a_replacement(harnesses, tmp_path):
    login = await _RotatingLogin(str(tmp_path / "auth.json"))
    login.response.set()
    model_runtime = await _create_model_runtime(login)

    # SDK factories may pass the same model runtime to every session.
    async def same_model_runtime():
        return model_runtime

    runtime = await _create_session_runtime(harnesses, model_runtime, same_model_runtime)

    await runtime.new_session()
    auth = await model_runtime.get_auth(PROVIDER_ID)
    assert auth is not None and auth.auth.api_key == "new-access"
    await runtime.dispose()


@pytest.mark.tonio
async def test_a_logins_catalog_refresh_cut_off_by_a_session_replacement_reports_no_timeout(
    harnesses, tmp_path, monkeypatch
):
    login = await _RotatingLogin(str(tmp_path / "auth.json"))
    runtime, model_runtime = await _create_replacing_session_runtime(harnesses, login)
    # Tests run with PIDREI_OFFLINE; the login's refresh must reach the network phase to refresh the token.
    refresh = model_runtime.refresh

    def network_refresh(options):
        options.allow_network = True
        return refresh(options)

    model_runtime.refresh = network_refresh
    # The 15 s timeout never fires here.
    monkeypatch.setattr(
        interactive_mode_module, "_TimeoutCancel", lambda _ms: SimpleNamespace(token=CancelToken(), timed_out=False)
    )

    state_lock = threading.RLock()

    # As interactive mode does: the swap is applied under the UI state lock.
    async def rebind(_session, swap) -> None:
        with state_lock:
            swap()

    runtime.set_rebind_session(rebind)
    warnings: list[str] = []
    flows_ended: list[tonio.Event] = []

    def spawn_flow(flow) -> None:
        ended = tonio.Event()
        flows_ended.append(ended)

        async def run() -> None:
            try:
                await flow
            finally:
                ended.set()

        tonio.spawn.without_tracking(run())

    async def noop_async(*_args):
        return None

    class _Context:
        _update_available_provider_count = staticmethod(lambda: None)
        _footer = SimpleNamespace(invalidate=lambda: None)
        _update_editor_border_color = staticmethod(lambda: None)
        show_status = staticmethod(lambda _message: None)
        show_error = staticmethod(lambda _message: None)
        show_warning = staticmethod(warnings.append)
        _maybe_warn_about_anthropic_subscription_auth = staticmethod(noop_async)
        ui = SimpleNamespace(request_render=lambda force=False: None, state_lock=state_lock)
        _spawn_flow = staticmethod(spawn_flow)

        @property
        def session(self):
            return runtime.session

    try:
        # The login's background catalog refresh refreshes the expired token and waits for the response.
        await InteractiveMode._complete_provider_authentication(_Context(), PROVIDER_ID, "Rotating", "api_key", None)
        await _wait(login.refresh_started, "the login's catalog refresh never refreshed the credential")
        await runtime.new_session()
        for ended in flows_ended:
            await _wait(ended, "a flow of the login never ended")
        assert warnings == []
    finally:
        login.response.set()
    await runtime.dispose()
    assert await login.tokens() == ("new-access", "new-refresh")
