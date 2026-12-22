"""Mirror of pi coding-agent test/model-runtime-credential-sync.test.ts.

pi's forever-pending promises (`new Promise(() => {})`) become gated
`tonio.Event`s released at test end so no parked task outlives its test
(a leftover would wedge interpreter shutdown on the shared test runtime).
"""

import threading
from dataclasses import replace

import pytest
import tonio.colored as tonio
from tonio.colored import sync

from pidrei.core.auth_storage import AuthStorage
from pidrei.core.model_runtime import CredentialSynchronizationError, ModelRuntime
from pidrei_ai.auth.types import ApiKeyCredential, AuthCheck, AuthResult, ModelAuth, ProviderAuth
from pidrei_ai.registry import ModelsPublication, ModelsRefreshOptions
from pidrei_ai.types import Model, ModelCost
from pidrei_utils.cancel import CancelToken
from tests.auth_lock_helpers import ObservedLock


def make_model(provider: str) -> Model:
    return Model(
        id="dynamic",
        name="Dynamic",
        api="openai-completions",
        provider=provider,
        base_url="https://example.test/v1",
        reasoning=False,
        input=["text"],
        cost=ModelCost(),
        context_window=1000,
        max_tokens=100,
    )


class Interaction:
    def __init__(self, cancel: CancelToken | None = None):
        self.cancel = cancel

    async def prompt(self, prompt):
        return "unused"

    def notify(self, event):
        pass


class ProviderDouble:
    def __init__(self, id: str, *, login=None, refresh_models=None, check=None):
        self.id = id
        self.name = id
        self.base_url = None
        self.headers = None
        self.filter_models = None
        self.chat_apis = self.image_apis = self.classifier_apis = None
        self.refresh_models_auth = None
        self._model = make_model(id)
        self._refresh_models = refresh_models

        async def default_login(_interaction):
            return ApiKeyCredential(key=f"{id}-key")

        async def default_check(_ctx, credential, _cancel):
            return AuthCheck(type="api_key", source="stored") if credential is not None else None

        async def resolve(_ctx, credential, _cancel):
            if credential is None:
                return None
            return AuthResult(auth=ModelAuth(api_key=credential.key), source="stored")

        from pidrei_ai.auth.types import ApiKeyAuth

        self.auth = ProviderAuth(
            api_key=ApiKeyAuth(
                name="API key",
                login=login if login is not None else default_login,
                check=check if check is not None else default_check,
                resolve=resolve,
            )
        )

    @property
    def has_dynamic_models(self) -> bool:
        return self._refresh_models is not None

    def get_models(self):
        return [self._model]

    async def refresh_models(self, context):
        if self._refresh_models is not None:
            await self._refresh_models(context)

    def stream(self, model, context, options=None):
        raise RuntimeError("unused")

    def stream_simple(self, model, context, options=None):
        raise RuntimeError("unused")


async def runtime_with_provider(registered, credentials: AuthStorage | None = None) -> ModelRuntime:
    runtime = await ModelRuntime(
        credentials=credentials if credentials is not None else AuthStorage.in_memory(),
        models_path=None,
        allow_model_network=False,
    )
    runtime.register_native_provider(registered)
    # A full refresh: it satisfies the refresh `register_native_provider`
    # requested (a provider-scoped one leaves it owed, and the detached drain
    # could then run inside a test and trip its offline-refresh gate).
    await runtime.refresh(ModelsRefreshOptions(allow_network=False))
    return runtime


@pytest.mark.tonio
async def test_publishes_locally_consistent_availability_before_login_and_logout_resolve():
    credentials = AuthStorage.in_memory()
    runtime = await runtime_with_provider(ProviderDouble("dynamic"), credentials)

    await runtime.login("dynamic", "api_key", Interaction())
    assert runtime.has_configured_auth("dynamic") is True
    assert "dynamic" in [entry.id for entry in runtime.get_available_snapshot()]
    assert await credentials.read("dynamic") == ApiKeyCredential(key="dynamic-key")

    await runtime.logout("dynamic")
    assert runtime.has_configured_auth("dynamic") is False
    assert not any(entry.provider == "dynamic" for entry in runtime.get_available_snapshot())
    assert await credentials.read("dynamic") is None


@pytest.mark.tonio
async def test_orders_same_provider_credential_operations_through_local_synchronization():
    login_started = tonio.Event()
    blocked_login = tonio.Event()
    credentials = AuthStorage.in_memory()

    async def blocked_login_fn(_interaction):
        login_started.set()
        await blocked_login.wait()
        return ApiKeyCredential(key="ordered-key")

    runtime = await runtime_with_provider(ProviderDouble("ordered", login=blocked_login_fn), credentials)
    # The per-provider operation lock (pi's promise chain), observed so the
    # test knows when the logout is queued.
    operations = ObservedLock(sync.Lock())
    runtime._credential_operations["ordered"] = operations

    async def run_login() -> None:
        await runtime.login("ordered", "api_key", Interaction())

    async def run_logout() -> None:
        await login_started.wait()
        # pi's `runtime.logout(...)` promise queues at once; a coroutine does
        # not run until awaited, so the logout is spawned and the check waits
        # until it is queued behind the login.
        logout = tonio.spawn(runtime.logout("ordered"))
        await operations.until(lambda lock: lock.arrived == 2)
        assert await credentials.read("ordered") is None
        blocked_login.set()
        await logout

    await tonio.spawn(run_login(), run_logout())
    assert await credentials.read("ordered") is None
    assert runtime.has_configured_auth("ordered") is False


@pytest.mark.tonio
async def test_allows_different_providers_to_run_credential_flows_concurrently():
    first_started = tonio.Event()
    second_started = tonio.Event()
    blocked = tonio.Event()

    async def login_one(_interaction):
        first_started.set()
        await blocked.wait()
        return ApiKeyCredential(key="one")

    async def login_two(_interaction):
        second_started.set()
        await blocked.wait()
        return ApiKeyCredential(key="two")

    runtime = await ModelRuntime(credentials=AuthStorage.in_memory(), models_path=None)
    runtime.register_native_provider(ProviderDouble("one", login=login_one))
    runtime.register_native_provider(ProviderDouble("two", login=login_two))
    await runtime.refresh(ModelsRefreshOptions(allow_network=False, providers=["one", "two"]))

    async def run_one() -> None:
        await runtime.login("one", "api_key", Interaction())

    async def run_two() -> None:
        await runtime.login("two", "api_key", Interaction())

    async def release() -> None:
        await first_started.wait()
        await second_started.wait()
        blocked.set()

    await tonio.spawn(run_one(), run_two(), release())


@pytest.mark.tonio
async def test_does_not_wait_for_unrelated_provider_availability_during_local_synchronization():
    state = {"stall": False}
    stall_release = tonio.Event()
    runtime = await ModelRuntime(credentials=AuthStorage.in_memory(), models_path=None)
    runtime.register_native_provider(ProviderDouble("target"))

    async def stalled_check(_ctx, _credential, _cancel):
        if state["stall"]:
            await stall_release.wait()

    runtime.register_native_provider(ProviderDouble("unrelated", check=stalled_check))
    await runtime.refresh(ModelsRefreshOptions(allow_network=False, providers=["target", "unrelated"]))
    state["stall"] = True

    try:
        await runtime.login("target", "api_key", Interaction())
        assert runtime.has_configured_auth("target") is True
        result = await runtime.refresh(ModelsRefreshOptions(allow_network=False, providers=["target"]))
        assert result.aborted is False
    finally:
        stall_release.set()


@pytest.mark.parametrize("operation", ["refresh", "cancel", "login"])
@pytest.mark.tonio
async def test_preserves_another_credentials_model_filter_during(operation):
    credentials = AuthStorage.in_memory(
        {"target": ApiKeyCredential(key="target-key"), "restricted": ApiKeyCredential(key="limited")}
    )
    runtime = await ModelRuntime(credentials=credentials, models_path=None)

    def visible_ids() -> list[str]:
        return [entry.id for entry in runtime.get_available_snapshot() if entry.provider == "restricted"]

    controller = CancelToken()
    during_refresh: list[list[str]] = []

    restricted = ProviderDouble("restricted")
    restricted.get_models = lambda: [make_model("restricted"), replace(make_model("restricted"), id="excluded")]
    restricted.filter_models = lambda models, credential: (
        models[:1] if credential is not None and credential.key == "limited" else models
    )
    runtime.register_native_provider(restricted)

    async def refresh_target(context):
        if not context.allow_network:
            return
        during_refresh.append(visible_ids())
        if operation == "cancel":
            controller.cancel()

    runtime.register_native_provider(ProviderDouble("target", refresh_models=refresh_target))
    await runtime.refresh(ModelsRefreshOptions(allow_network=False))
    assert visible_ids() == ["dynamic"]

    if operation == "login":
        await runtime.login("target", "api_key", Interaction())
    else:
        result = await runtime.refresh(
            ModelsRefreshOptions(providers=["target"], allow_network=True, cancel=controller)
        )
        assert result.aborted is (operation == "cancel")
        assert during_refresh == [["dynamic"]]
    assert visible_ids() == ["dynamic"]


@pytest.mark.tonio
async def test_a_full_pass_carries_a_provider_with_a_check_in_flight_by_id():
    # pidrei-only: pi's full pass supersedes a provider's running check; here it leaves that provider's
    # approved ids in place (`_provider_availability_inflight`), with the current catalog's definitions.
    id = "in-flight"
    blocked: list[None] = []
    blocked_guard = threading.Lock()
    both_blocked = tonio.Event()
    release = tonio.Event()
    state = {"block": False}

    async def check(_ctx, credential, _cancel):
        # The provider's own pass checks twice (availability and auth); the full pass after it must not block.
        with blocked_guard:
            block = state["block"]
            if block:
                blocked.append(None)
                if len(blocked) == 2:
                    state["block"] = False
                    both_blocked.set()
        if block:
            await release.wait(10)
        return AuthCheck(type="api_key", source="stored") if credential is not None else None

    catalog = [make_model(id), replace(make_model(id), id="removed")]
    registered = ProviderDouble(id, check=check)
    registered.get_models = lambda: catalog
    runtime = await runtime_with_provider(registered)
    await runtime.set_runtime_api_key(id, "key")

    state["block"] = True
    change = tonio.spawn(runtime.set_runtime_api_key(id, "next-key"))
    try:
        await both_blocked.wait(5)
        assert both_blocked.is_set()
        catalog = [replace(make_model(id), context_window=2000), replace(make_model(id), id="added")]
        available = [entry for entry in await runtime.get_available() if entry.provider == id]
        assert [(entry.id, entry.context_window) for entry in available] == [("dynamic", 2000)]
    finally:
        release.set()
    await change
    assert [entry.id for entry in runtime.get_available_snapshot() if entry.provider == id] == ["dynamic", "added"]


@pytest.mark.tonio
async def test_reports_cancellation_that_occurs_during_provider_scoped_availability():
    state = {"block": False}
    started = tonio.Event()
    release = tonio.Event()
    id = "cancelled-availability"
    catalog = [make_model(id), replace(make_model(id), id="removed")]

    async def refresh_models(context):
        if not state["block"]:
            return

        def update() -> None:
            nonlocal catalog
            catalog = [replace(make_model(id), context_window=2000), replace(make_model(id), id="added")]

        await context.publish(ModelsPublication(update=update))

    async def blocking_check(_ctx, credential, _cancel):
        if state["block"]:
            started.set()
            await release.wait()
        return AuthCheck(type="api_key", source="stored") if credential is not None else None

    registered = ProviderDouble(id, refresh_models=refresh_models, check=blocking_check)
    registered.get_models = lambda: catalog
    runtime = await runtime_with_provider(registered)
    await runtime.set_runtime_api_key(registered.id, "key")

    def visible() -> list[tuple[str, int]]:
        return [(entry.id, entry.context_window) for entry in runtime.get_available_snapshot() if entry.provider == id]

    assert visible() == [("dynamic", 1000), ("removed", 1000)]
    state["block"] = True
    controller = CancelToken()
    outcome: dict = {}

    async def run_refresh() -> None:
        outcome["result"] = await runtime.refresh(
            ModelsRefreshOptions(allow_network=False, providers=[registered.id], cancel=controller)
        )

    async def drive() -> None:
        await started.wait(5)
        outcome["while_blocked"] = visible() if started.is_set() else None
        controller.cancel()

    try:
        await tonio.spawn(run_refresh(), drive())
        assert outcome["while_blocked"] == [("dynamic", 2000)]
        assert outcome["result"].aborted is True
        assert visible() == [("dynamic", 2000)]
    finally:
        release.set()


@pytest.mark.tonio
async def test_does_not_run_network_refresh_inside_the_credential_operation_chain():
    network_calls = {"count": 0}
    network_release = tonio.Event()

    async def refresh_models(context):
        if context.allow_network:
            network_calls["count"] += 1
            await network_release.wait()

    runtime = await runtime_with_provider(ProviderDouble("local-only", refresh_models=refresh_models))

    try:
        await runtime.login("local-only", "api_key", Interaction())
        assert network_calls["count"] == 0
        assert runtime.has_configured_auth("local-only") is True
    finally:
        network_release.set()


@pytest.mark.tonio
async def test_applies_the_runtimes_network_switch_to_a_refresh_that_names_no_allow_network():
    # pidrei-only: pi's `options.allowNetwork ?? this.modelNetworkEnabled`. The suite runs offline
    # (PIDREI_OFFLINE=1), so the runtime's switch is off.
    seen: list[bool] = []

    async def refresh_models(context):
        seen.append(context.allow_network)

    runtime = await runtime_with_provider(ProviderDouble("one", refresh_models=refresh_models))
    await runtime.set_runtime_api_key("one", "one-key")
    seen.clear()

    await runtime.refresh(ModelsRefreshOptions(providers=["one"]))

    assert seen
    assert not any(seen)


@pytest.mark.tonio
async def test_keeps_provider_scoped_refreshes_from_superseding_unrelated_providers():
    started = tonio.Event()
    blocked = tonio.Event()
    received: dict = {}

    async def refresh_one_models(context):
        if not context.allow_network:
            return
        received["cancel"] = context.cancel
        started.set()
        await blocked.wait()

    runtime = await ModelRuntime(credentials=AuthStorage.in_memory(), models_path=None)
    runtime.register_native_provider(ProviderDouble("one", refresh_models=refresh_one_models))
    runtime.register_native_provider(ProviderDouble("two"))
    # Each registration spawned a detached full-refresh drain; only an
    # unscoped refresh clears the request flag, so run one now — otherwise a
    # lagging drain rebuilds every provider mid-test and supersedes (cancels)
    # exactly the refresh of "one" this test observes.
    await runtime.refresh(ModelsRefreshOptions(allow_network=False))
    await runtime.refresh(ModelsRefreshOptions(allow_network=False, providers=["one", "two"]))
    await runtime.set_runtime_api_key("one", "one-key")
    await runtime.set_runtime_api_key("two", "two-key")

    async def run_first() -> None:
        await runtime.refresh(ModelsRefreshOptions(allow_network=True, providers=["one"]))

    async def drive() -> None:
        await started.wait()
        await runtime.refresh(ModelsRefreshOptions(allow_network=True, providers=["two"]))
        assert received["cancel"].cancelled is False
        blocked.set()

    await tonio.spawn(run_first(), drive())


@pytest.mark.tonio
async def test_waits_for_a_committed_credential_mutation_to_settle_before_reporting_cancellation():
    committed = tonio.Event()
    mutation_finished = tonio.Event()
    state: dict = {"stored": None}

    class DelayedCommitStore:
        async def read(self, _provider_id, options=None):
            return state["stored"]

        async def list(self, options=None):
            from pidrei_ai.auth.types import CredentialInfo

            if state["stored"] is None:
                return []
            return [CredentialInfo(provider_id="delayed-commit", type=state["stored"].type)]

        async def modify(self, _provider_id, update, options=None):
            next_credential = await update(state["stored"])
            if next_credential is not None:
                state["stored"] = next_credential
            committed.set()
            await mutation_finished.wait()
            state["settled_before_mutation_finished"] = outcome["settled"]
            return state["stored"]

        async def delete(self, _provider_id, options=None):
            state["stored"] = None

    runtime = await ModelRuntime(credentials=DelayedCommitStore(), models_path=None)
    runtime.register_native_provider(ProviderDouble("delayed-commit"))
    await runtime.refresh(ModelsRefreshOptions(allow_network=False, providers=["delayed-commit"]))
    controller = CancelToken()
    outcome: dict = {"settled": False}

    async def run_login() -> None:
        try:
            await runtime.login("delayed-commit", "api_key", Interaction(cancel=controller))
            outcome["error"] = None
        except BaseException as error:
            outcome["error"] = error
        finally:
            outcome["settled"] = True

    async def drive() -> None:
        await committed.wait()
        controller.cancel()
        mutation_finished.set()

    # pidrei adaptation: rather than pausing after the abort and asserting
    # the login is still pending (a window a slow runner overruns), the
    # mutation records whether the login had settled by the time it finished.
    # Correct code cannot fail this. A regression that settles on the cancel is
    # caught only if it settles before the mutation resumes: correct code does
    # nothing observable on cancel (the caller stays parked on the operation's
    # `done`), so there is no event to wait for, and adding one would be a
    # test-only production hook.
    await tonio.spawn(run_login(), drive())
    assert state["settled_before_mutation_finished"] is False
    assert isinstance(outcome["error"], CredentialSynchronizationError)
    assert outcome["error"].credential == ApiKeyCredential(key="delayed-commit-key")
    assert state["stored"] == ApiKeyCredential(key="delayed-commit-key")


@pytest.mark.tonio
async def test_reports_a_typed_error_when_cancellation_interrupts_post_commit_synchronization():
    state = {"block": False}
    cache_refresh_started = tonio.Event()
    release = tonio.Event()
    credentials = AuthStorage.in_memory()

    async def refresh_models(context):
        if not context.allow_network and state["block"]:
            cache_refresh_started.set()
            await release.wait()

    runtime = await runtime_with_provider(ProviderDouble("cancelled-sync", refresh_models=refresh_models), credentials)
    state["block"] = True
    controller = CancelToken()
    outcome: dict = {}

    async def run_login() -> None:
        try:
            await runtime.login("cancelled-sync", "api_key", Interaction(cancel=controller))
            outcome["error"] = None
        except BaseException as error:
            outcome["error"] = error

    async def drive() -> None:
        await cache_refresh_started.wait()
        controller.cancel()

    try:
        await tonio.spawn(run_login(), drive())
        error = outcome["error"]
        assert isinstance(error, CredentialSynchronizationError)
        assert error.provider_id == "cancelled-sync"
        assert error.operation == "login"
        assert error.credential == ApiKeyCredential(key="cancelled-sync-key")
        assert await credentials.read("cancelled-sync") == ApiKeyCredential(key="cancelled-sync-key")
    finally:
        release.set()


@pytest.mark.tonio
async def test_reports_committed_credentials_when_local_synchronization_fails():
    state = {"fail": False}
    credentials = AuthStorage.in_memory()

    async def refresh_models(context):
        if not context.allow_network and state["fail"]:
            raise RuntimeError("cache restore failed")

    runtime = await runtime_with_provider(ProviderDouble("broken-sync", refresh_models=refresh_models), credentials)
    state["fail"] = True

    with pytest.raises(CredentialSynchronizationError) as exc_info:
        await runtime.login("broken-sync", "api_key", Interaction())
    assert exc_info.value.provider_id == "broken-sync"
    assert exc_info.value.operation == "login"
    assert exc_info.value.credential == ApiKeyCredential(key="broken-sync-key")
    assert await credentials.read("broken-sync") == ApiKeyCredential(key="broken-sync-key")
