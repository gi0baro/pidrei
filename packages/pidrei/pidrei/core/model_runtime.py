"""Mirror of pi coding-agent src/core/model-runtime.ts.

Configured pidrei-ai Models collection used by the coding agent and SDK
consumers.

Deviations from pi (documented):
- radius gateway providers are not ported at all. pi lets models.json declare
  `oauth: "radius"` to swap in a radius builtin; the provider was a documented
  drop, and Phase 6 removed the last remnants of the pathway, so the key is now
  an unrecognised entry that models.json ignores and such configs compose as
  plain api-key providers.
- `PI_OFFLINE` → `PIDREI_OFFLINE`.
"""

import os
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Any

import tonio.colored as tonio
from tonio.colored import sync

from pidrei_ai.api.lazy import _cancel_of, call_stream_into, lazy_stream
from pidrei_ai.auth.resolve import AuthResolutionOverrides, ModelsError
from pidrei_ai.auth.types import (
    ApiKeyCredential,
    AuthCheck,
    AuthInteraction,
    AuthOperationOptions,
    AuthResult,
    AuthType,
    Credential,
    CredentialInfo,
    CredentialStore,
    LoginOptions,
)
from pidrei_ai.models_store import ModelsStore
from pidrei_ai.providers.all import (
    builtin_providers,
    get_builtin_model_data_generated_at,
    google_ai_ultra_provider,
)
from pidrei_ai.providers.openrouter import personalize_openrouter_catalog
from pidrei_ai.registry import (
    ModelsRefreshOptions,
    ModelsRefreshResult,
    Provider,
    clamp_thinking_level,
    create_models,
)
from pidrei_ai.types import (
    AnyModel,
    AssistantImages,
    AssistantMessage,
    ClassifierContext,
    ClassifierModel,
    ClassifierOptions,
    ClassifierResult,
    Context,
    DeferredHandle,
    ImageModel,
    ImagesContext,
    ImagesOptions,
    Message,
    Model,
    ModelThinkingLevel,
    ModelType,
    ProviderRequestOptions,
    SimpleStreamOptions,
    StreamOptions,
    TranscriptContext,
)
from pidrei_ai.utils.headers import merge_headers
from pidrei_ai.utils.identity import get_opencode_session_headers
from pidrei_ai.utils.model_operations import (
    assert_chat_model,
    assert_classifier_input_supported,
    assert_classifier_model,
    assert_image_model,
    classifier_error_result,
    image_error_result,
)
from pidrei_ai.utils.transcript import normalize_context
from pidrei_utils.cancel import CancelToken, combine_cancel_tokens

from ..config import get_agent_dir
from ..utils.abort import operation_cancel
from .auth_storage import AuthStorage
from .client_identity import PIDREI_GOOGLE_AI_ULTRA_CLIENT
from .model_config import ModelConfig
from .models_store import FileModelsStore, InMemoryCodingAgentModelsStore
from .provider_composer import (
    AuthStatus,
    CompatibilityRequestConfig,
    ProviderConfigInput,
    compose_model_provider,
    configured_request_auth_status,
    resolve_compatibility_request_config,
    resolve_configured_model_headers,
    validate_extension_provider,
)
from .remote_catalog import with_personalized_catalog, with_remote_catalog
from .runtime_credentials import RuntimeCredentials
from .virtual_models import (
    FailedRoute,
    ModelRoute,
    ModelRouteReason,
    ModelRouteRequest,
    RoutedResponse,
    RouteFn,
    VirtualModelDefinition,
    create_virtual_model,
    find_latest_response,
    is_virtual_model,
    with_virtual_models,
)


@dataclass(slots=True)
class _Snapshot:
    all: list[Model] = field(default_factory=list)
    available: list[Model] = field(default_factory=list)
    configured_providers: set[str] = field(default_factory=set)
    stored_providers: set[str] = field(default_factory=set)
    auth: dict[str, AuthCheck | None] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class _RegisteredVirtualModel:
    model: Model
    route: RouteFn


@dataclass(slots=True, frozen=True)
class _CompositionEpoch:
    """One immutable snapshot of the provider-composition inputs, published
    by `_publish_composition` under `_composition_guard` and pinned by
    readers with a single attribute read (spec/concurrency.md, configuration
    epochs; the pattern `_Snapshot` established for availability). The working dicts
    stay writer-private under the guard; the epoch's dicts are copies that
    are never mutated after publication, so an operation that pins the epoch
    can never see config from one composition pass and extension providers
    or errors from another — and never trips over a concurrently-mutated
    dict while iterating."""

    config: ModelConfig
    extension_providers: dict[str, ProviderConfigInput]
    native_extension_providers: dict[str, Provider]
    composition_errors: dict[str, str]
    # Virtual models by provider id, then model id.
    virtual_models: dict[str, dict[str, _RegisteredVirtualModel]]


def _cancelled(options: ProviderRequestOptions | None) -> bool:
    """pi: `options?.signal?.aborted`."""
    return options is not None and options.cancel is not None and options.cancel.cancelled


def _filter_catalog(all_models: list[Model], approved: list[Model]) -> list[Model]:
    """The models of the catalog ``all_models`` whose provider and id are in
    ``approved`` (pi: `filteredCatalog`).

    Both models.json and a provider refresh can change the catalog before an
    availability check runs. Cancellation does not roll those changes back.
    Keep eligibility by provider and id, not by model object: a removed id
    disappears, a retained id uses its current definition, and a new id waits
    for approval. Unlike `_update_model_snapshot()`, this never infers
    eligibility from configured auth.

    The caller reads the catalog before it takes `_availability_guard`, as
    every snapshot write does: reading it can run extension code
    (`modify_models`, a native provider's `get_models`), which must not run
    under that lock.
    """
    ids = {(model.provider, model.id) for model in approved}
    return [model for model in all_models if (model.provider, model.id) in ids]


def _unwrap_spawn_error(error: Exception) -> Exception:
    """tonio surfaces child failures as ExceptionGroup('SpawnExceptionGroup');
    pi's contract exposes the underlying error — unwrap single-child groups."""
    while (
        isinstance(error, ExceptionGroup) and len(error.exceptions) == 1 and isinstance(error.exceptions[0], Exception)
    ):
        error = error.exceptions[0]
    return error


@dataclass(slots=True, kw_only=True)
class ModelRuntimeAuthOverrides:
    api_key: str | None = None
    env: dict[str, str] | None = None
    #: Require this much remaining OAuth-token validity; defaults to five minutes.
    min_oauth_validity_ms: int | None = None
    cancel: CancelToken | None = None


type CredentialSynchronizationOperation = str  # "login" | "logout" | "setRuntimeApiKey" | "removeRuntimeApiKey"


class _CancelBoundInteraction:
    """pi: `{ ...interaction, signal }` — the interaction surface with the
    operation's cancel token bound."""

    __slots__ = ("_base", "cancel")

    def __init__(self, base: AuthInteraction, cancel: CancelToken):
        self._base = base
        self.cancel = cancel

    def prompt(self, prompt: Any) -> Awaitable[str]:
        return self._base.prompt(prompt)

    def notify(self, event: Any) -> None:
        self._base.notify(event)


class CredentialSynchronizationError(Exception):
    """Credentials changed successfully, but the local model/auth snapshot could
    not be synchronized."""

    def __init__(
        self,
        provider_id: str,
        operation: CredentialSynchronizationOperation,
        credential: Credential | None,
        *,
        cause: BaseException | None = None,
    ):
        super().__init__(f"Credential {operation} committed for {provider_id}, but local synchronization failed")
        self.provider_id = provider_id
        self.operation = operation
        self.credential = credential
        if cause is not None:
            self.__cause__ = cause


@dataclass(frozen=True, slots=True, kw_only=True)
class _RuntimeOptions:
    """`ModelRuntime`'s constructor arguments, applied when it is awaited."""

    credentials: CredentialStore | None
    auth_path: str | None
    models_path: object
    models_store: ModelsStore | None
    models_store_path: str | None
    allow_model_network: bool
    model_refresh_timeout_ms: float | None
    catalog_base_url: str | None
    cancel: CancelToken | None
    refresh_on_create: bool


class ModelRuntime:
    """`await ModelRuntime(...)` loads the credentials, `models.json` and the
    builtin providers, then (by default) refreshes the models. `__init__` only
    stores the options; the runtime is usable once awaited."""

    def __init__(
        self,
        *,
        credentials: CredentialStore | None = None,
        auth_path: str | None = None,
        models_path: object = ...,  # str path; None disables models.json entirely; default ~/.pidrei/agent/models.json
        models_store: ModelsStore | None = None,
        models_store_path: str | None = None,
        allow_model_network: bool = False,
        model_refresh_timeout_ms: float | None = None,
        catalog_base_url: str | None = None,
        cancel: CancelToken | None = None,
        refresh_on_create: bool = True,
    ):
        self._options = _RuntimeOptions(
            credentials=credentials,
            auth_path=auth_path,
            models_path=models_path,
            models_store=models_store,
            models_store_path=models_store_path,
            allow_model_network=allow_model_network,
            model_refresh_timeout_ms=model_refresh_timeout_ms,
            catalog_base_url=catalog_base_url,
            cancel=cancel,
            refresh_on_create=refresh_on_create,
        )

    def _init_state(
        self,
        credentials: RuntimeCredentials,
        config: ModelConfig,
        models_path: str | None,
        models_store: ModelsStore,
        providers: list[Provider],
        model_network_enabled: bool,
    ) -> None:
        self._credentials = credentials
        self._config = config
        self._models_path = models_path
        self._model_network_enabled = model_network_enabled
        self._default_builtins: dict[str, Provider] = {provider.id: provider for provider in providers}
        self._builtins: dict[str, Provider] = dict(self._default_builtins)
        self._native_extension_providers: dict[str, Provider] = {}
        self._extension_providers: dict[str, ProviderConfigInput] = {}
        # Virtual models by provider id, then model id. The inner dicts are
        # replaced, never mutated, so the epoch's shallow copy stays stable.
        self._virtual_models: dict[str, dict[str, _RegisteredVirtualModel]] = {}
        self._composition_errors: dict[str, str] = {}
        self._snapshot = _Snapshot()
        self._availability_refresh_seq = 0
        self._availability_error_seq = 0
        # One credential-driven availability pass per provider at a time (see
        # `_refresh_provider_availability`).
        self._provider_availability_locks: dict[str, sync.Lock] = {}
        # Providers with a credential-driven availability pass in flight, by
        # count (see `_refresh_provider_availability`). pi supersedes those from
        # a newer full pass by bumping their seq; that is safe on one loop,
        # where the full pass can only have started after the credential write
        # it is racing. Here the two run on different threads, so the full pass
        # can be carrying pre-credential data and still be the "newer" one by
        # seq — it would then drop the login's publish and republish the state
        # from before the login. The full pass leaves these providers alone
        # instead, and the pass that owns them publishes its own merge.
        self._provider_availability_inflight: dict[str, int] = {}
        # Guards every mutation of the availability state above (the seq
        # counters, the inflight map, the error slot) and every
        # read-modify-write of `_snapshot`. pi's seq guards are check-then-act
        # sections with no await between check and publish, atomic on one
        # loop; here passes run on different threads, so an unguarded pass can
        # pass its seq check, lose the CPU while a credential-driven pass
        # bumps the seq and publishes, then clobber that publish with
        # pre-credential data. Held only across sync sections, never an await.
        self._availability_guard = threading.Lock()
        self._availability_error: str | None = None
        # Per-provider serialized credential operations (pi chains promises;
        # here one FIFO lock per provider, created on first use).
        self._credential_operations: dict[str, sync.Lock] = {}
        self._credential_operations_guard = threading.Lock()
        # pi composes providers on one event loop, so a mutation and a rebuild
        # can never interleave. Here a detached refresh rebuilds on another
        # thread while a caller registers or unregisters on this one, and the
        # window inside _recompose_provider (compose, *then* publish) is wide
        # enough to lose an unregister. Every mutation of the composition
        # inputs and every publish of a composed provider holds this.
        self._composition_guard = threading.RLock()
        # Serializes whole `refresh()` runs. pi's `void this.refresh(...)` from
        # registerProvider overlaps the caller's awaited refresh only at await
        # points on one thread; here two refreshes genuinely run in parallel,
        # and one's `_rebuild_providers()` replaces the composed provider
        # objects the other is mid-way through populating (the legacy-OAuth
        # credential landed on stale objects; seen as a macOS-CI failure).
        self._refresh_serial = sync.Lock()
        # Serialization alone is not enough: a spawned trigger that acquires
        # the lock *after* an awaited refresh returned would rebuild the
        # providers again and readers of the live registry (`get_model`) see
        # the de-projected window. pi never hits this because its microtask
        # FIFO finishes the fire-and-forget refresh before the awaited one
        # resolves. Triggers therefore only *request* a refresh; any run
        # clears the flag at its start, satisfying every request made before
        # it — so no run happens after an awaited refresh unless state
        # actually changed since that refresh began.
        self._refresh_requested = False
        # Cancelled by dispose(), so a replaced runtime starts no new OAuth refresh.
        self._lifetime = CancelToken()
        # Published composition epoch; see _CompositionEpoch. Seeded here so
        # readers never observe a missing epoch, republished by every
        # composition mutation.
        self._composition = _CompositionEpoch(
            config=config,
            extension_providers={},
            native_extension_providers={},
            composition_errors={},
            virtual_models={},
        )
        self._models = create_models(credentials=credentials, models_store=models_store)
        self._rebuild_providers()

    def __await__(self):
        return self._start().__await__()

    async def _start(self) -> ModelRuntime:
        options = self._options
        runtime_credentials = RuntimeCredentials(
            options.credentials if options.credentials is not None else await AuthStorage(options.auth_path)
        )
        resolved_models_path: str | None
        if options.models_path is None:
            resolved_models_path = None
        elif options.models_path is ...:
            resolved_models_path = os.path.join(get_agent_dir(), "models.json")
        else:
            resolved_models_path = options.models_path
        config = await ModelConfig.load(resolved_models_path)
        models_store = options.models_store
        if models_store is None:
            if resolved_models_path:
                store_path = (
                    options.models_store_path
                    if options.models_store_path is not None
                    else os.path.join(os.path.dirname(resolved_models_path), "models-store.json")
                )
                models_store = FileModelsStore(store_path)
            else:
                models_store = InMemoryCodingAgentModelsStore()
        builtin_model_data_generated_at = await get_builtin_model_data_generated_at()
        providers = [
            # OpenRouter narrows the catalog to the models, limits and prices of the user's key.
            with_personalized_catalog(
                provider, personalize_openrouter_catalog, options.catalog_base_url, builtin_model_data_generated_at
            )
            if provider.id == "openrouter"
            else with_remote_catalog(provider, options.catalog_base_url, builtin_model_data_generated_at)
            for provider in [*builtin_providers(), google_ai_ultra_provider(PIDREI_GOOGLE_AI_ULTRA_CLIENT)]
        ]
        self._init_state(
            runtime_credentials,
            config,
            resolved_models_path,
            models_store,
            providers,
            os.environ.get("PIDREI_OFFLINE") is None,
        )
        self._rebuild_providers()
        refresh_from_network = self._model_network_enabled and options.allow_model_network is True
        timeout_ms = options.model_refresh_timeout_ms
        controller = CancelToken() if refresh_from_network and timeout_ms is not None else None
        settled = tonio.Event()
        if controller is not None:
            timeout_s = timeout_ms / 1000

            async def watchdog() -> None:
                await settled.wait(timeout_s)
                if not settled.is_set():
                    controller.cancel()

            tonio.spawn.without_tracking(watchdog())
        combined = combine_cancel_tokens(options.cancel, controller)
        try:
            if options.refresh_on_create:
                await self.refresh(ModelsRefreshOptions(allow_network=refresh_from_network, cancel=combined.token))
        finally:
            combined.cleanup()
            settled.set()
        return self

    # -- provider composition --------------------------------------------------

    def _provider_ids(self) -> list[str]:
        seen: dict[str, None] = {}
        for source in (
            self._builtins.keys(),
            self._native_extension_providers.keys(),
            self._config.get_provider_ids(),
            self._extension_providers.keys(),
            self._virtual_models.keys(),
        ):
            for provider_id in source:
                seen[provider_id] = None
        return list(seen.keys())

    def _publish_composition(self) -> None:
        """Publish an immutable epoch of the composition inputs. Callers hold
        `_composition_guard`; the copies taken here are never mutated after
        the rebind, so readers pin `self._composition` lock-free."""
        self._composition = _CompositionEpoch(
            config=self._config,
            extension_providers=dict(self._extension_providers),
            native_extension_providers=dict(self._native_extension_providers),
            composition_errors=dict(self._composition_errors),
            virtual_models=dict(self._virtual_models),
        )

    def _recompose_provider(self, provider_id: str) -> Provider | None:
        """Returns the provider without virtual models, or None when only virtual models define it."""
        with self._composition_guard:
            try:
                provider = self._compose_provider(provider_id)
                virtual_models = [entry.model for entry in self._virtual_models.get(provider_id, {}).values()]
                if virtual_models:
                    self._models.set_provider(with_virtual_models(provider_id, provider, virtual_models))
                elif provider is not None:
                    self._models.set_provider(provider)
                else:
                    self._models.delete_provider(provider_id)
                return provider
            finally:
                self._publish_composition()

    def _compose_provider(self, provider_id: str) -> Provider | None:
        """The provider without virtual models, or None when nothing defines it.
        Callers hold `_composition_guard`."""
        base = self._native_extension_providers.get(provider_id) or self._builtins.get(provider_id)
        extension = self._extension_providers.get(provider_id)
        if self._config.get_provider(provider_id) is None and extension is None:
            # No overlays: use the builtin untouched so its auth/login/stream behavior is exact.
            self._composition_errors.pop(provider_id, None)
            return base
        try:
            provider = compose_model_provider(provider_id, base, self._config, extension)
            self._composition_errors.pop(provider_id, None)
            return provider
        except Exception as error:
            self._composition_errors[provider_id] = str(error)
            return base

    def _rebuild_providers(self) -> None:
        # pi clears the collection and recomposes; its event loop makes that
        # atomic. Here mutations run truly in parallel with readers (detached
        # refresh tasks), so rebuild in place: recompose every desired
        # provider, then drop only the removed ones — no empty window.
        with self._composition_guard:
            self._composition_errors.clear()
            desired = set(self._provider_ids())
            for provider_id in desired:
                self._recompose_provider(provider_id)
            for provider in self._models.get_providers():
                if provider.id not in desired:
                    self._models.delete_provider(provider.id)
            # Covers the empty-desired edge (no _recompose_provider call
            # published the cleared error map).
            self._publish_composition()
            self._update_model_snapshot()

    def _update_model_snapshot(self) -> None:
        all_models = list(self._models.get_models())
        with self._availability_guard:
            self._snapshot = replace(
                self._snapshot,
                all=all_models,
                available=[model for model in all_models if model.provider in self._snapshot.configured_providers],
            )

    # -- availability ----------------------------------------------------------

    async def _run_availability_refresh(self, seq: int, error_seq: int, cancel: CancelToken) -> None:
        providers = self._models.get_providers()
        options = AuthOperationOptions(cancel=cancel)

        async def check_one(provider: Provider) -> tuple[str, AuthCheck | None]:
            return provider.id, await self._models.check_auth(provider.id, options)

        async def check_all() -> list[tuple[str, AuthCheck | None]]:
            if not providers:
                return []
            return await tonio.map(check_one, providers)

        available, checks, credentials = await tonio.spawn(
            self._models.get_available(None, options), check_all(), self._credentials.list(options)
        )
        all_models = list(self._models.get_models())
        with self._availability_guard:
            # A newer rebuild was requested while this one was in flight; drop
            # this result so a slow, superseded refresh cannot clobber the
            # snapshot with stale data.
            if seq != self._availability_refresh_seq:
                return
            auth = dict(checks)
            configured_providers = {provider_id for provider_id, check in checks if check is not None}
            stored_providers = {entry.provider_id for entry in credentials}
            inflight = frozenset(self._provider_availability_inflight)
            if inflight:
                # These providers belong to a credential-driven pass that has
                # not published yet; carry their current state through
                # untouched rather than overwrite it with this pass's reading
                # (see the note on `_provider_availability_inflight`). Their
                # models are carried by id, with the current definitions.
                previous = self._snapshot
                for provider_id in inflight:
                    auth.pop(provider_id, None)
                    configured_providers.discard(provider_id)
                    stored_providers.discard(provider_id)
                    if provider_id in previous.auth:
                        auth[provider_id] = previous.auth[provider_id]
                    if provider_id in previous.configured_providers:
                        configured_providers.add(provider_id)
                    if provider_id in previous.stored_providers:
                        stored_providers.add(provider_id)
                available_models = _filter_catalog(
                    all_models,
                    [
                        *[model for model in available if model.provider not in inflight],
                        *[model for model in previous.available if model.provider in inflight],
                    ],
                )
            else:
                available_models = list(available)
            self._snapshot = _Snapshot(
                all=all_models,
                available=available_models,
                configured_providers=configured_providers,
                stored_providers=stored_providers,
                auth=auth,
            )
            if error_seq == self._availability_error_seq:
                self._availability_error = None

    async def _queue_availability_refresh(self, cancel: CancelToken | None = None) -> None:
        with self._availability_guard:
            self._availability_refresh_seq += 1
            seq = self._availability_refresh_seq
            # pi bumps every provider seq here so this pass supersedes any
            # provider-scoped one still in flight. That invalidation is what
            # `_run_availability_refresh` now expresses through
            # `_provider_availability_inflight` instead — bumping the seq would
            # make the in-flight pass drop its own, newer publish.
            self._availability_error_seq += 1
            error_seq = self._availability_error_seq
        effective_cancel = cancel if cancel is not None else CancelToken()
        try:
            await self._run_availability_refresh(seq, error_seq, effective_cancel)
        except Exception as error:
            unwrapped = _unwrap_spawn_error(error)
            with self._availability_guard:
                # Only the latest requested rebuild owns the error state.
                if error_seq == self._availability_error_seq and not effective_cancel.cancelled:
                    self._availability_error = str(unwrapped)
            raise unwrapped from error

    async def _refresh_provider_availability(self, provider_id: str, cancel: CancelToken) -> None:
        """One credential-driven availability pass for ``provider_id``. It can
        change eligibility only for that provider.

        pi drops the older of two overlapping passes by provider seq. That is
        safe on one loop: the pass that bumps last is always the one that
        started last, and a caller's own pass is never the dropped one unless
        something newer has already run. Here the passes run on different
        threads, so a login's pass could be superseded by the tail of a
        refresh its own recompose had just cancelled — and `login()` returned
        with the pre-credential snapshot still live, the correct publish
        landing a moment later, unawaited. Passes are serialized per provider
        instead: every caller returns after a publish that saw its credential
        state, and a later pass simply publishes later.
        """
        with self._availability_guard:
            lock = self._provider_availability_locks.get(provider_id)
            if lock is None:
                lock = self._provider_availability_locks[provider_id] = sync.Lock()
        async with lock:
            await self._run_provider_availability_refresh(provider_id, cancel)

    async def _run_provider_availability_refresh(self, provider_id: str, cancel: CancelToken) -> None:
        with self._availability_guard:
            # Invalidate any full availability pass that started before this credential change.
            self._availability_refresh_seq += 1
            self._availability_error_seq += 1
            error_seq = self._availability_error_seq
            self._provider_availability_inflight[provider_id] = (
                self._provider_availability_inflight.get(provider_id, 0) + 1
            )
        options = AuthOperationOptions(cancel=cancel)
        try:
            available, auth, credential = await tonio.spawn(
                self._models.get_available(provider_id, options),
                self._models.check_auth(provider_id, options),
                self._credentials.read(provider_id, options),
            )
            cancel.raise_if_cancelled()
            all_models = list(self._models.get_models())
            with self._availability_guard:
                configured_providers = set(self._snapshot.configured_providers)
                stored_providers = set(self._snapshot.stored_providers)
                auth_by_provider = dict(self._snapshot.auth)
                if auth is not None:
                    configured_providers.add(provider_id)
                    auth_by_provider[provider_id] = auth
                else:
                    configured_providers.discard(provider_id)
                    auth_by_provider.pop(provider_id, None)
                if credential is not None:
                    stored_providers.add(provider_id)
                else:
                    stored_providers.discard(provider_id)
                others = [model for model in self._snapshot.available if model.provider != provider_id]
                self._snapshot = _Snapshot(
                    all=all_models,
                    available=_filter_catalog(all_models, [*others, *available]),
                    configured_providers=configured_providers,
                    stored_providers=stored_providers,
                    auth=auth_by_provider,
                )
                if error_seq == self._availability_error_seq:
                    self._availability_error = None
        except Exception as error:
            unwrapped = _unwrap_spawn_error(error)
            with self._availability_guard:
                if error_seq == self._availability_error_seq and not cancel.cancelled:
                    self._availability_error = str(unwrapped)
            raise unwrapped from error
        finally:
            with self._availability_guard:
                remaining = self._provider_availability_inflight.get(provider_id, 0) - 1
                if remaining > 0:
                    self._provider_availability_inflight[provider_id] = remaining
                else:
                    self._provider_availability_inflight.pop(provider_id, None)

    # -- reads -----------------------------------------------------------------

    def get_providers(self) -> list[Provider]:
        return self._models.get_providers()

    def get_provider(self, provider_id: str) -> Provider | None:
        return self._models.get_provider(provider_id)

    def get_models(self, provider_id: str | None = None) -> list[Model]:
        return self._models.get_models(provider_id)

    def get_model(self, provider_id: str, model_id: str) -> Model | None:
        return self._models.get_model(provider_id, model_id)

    def get_models_of_type(self, type: ModelType, provider_id: str | None = None) -> list[AnyModel]:
        return self._models.get_models_of_type(type, provider_id)

    def get_model_of_type(self, type: ModelType, provider_id: str, model_id: str) -> AnyModel | None:
        return self._models.get_model_of_type(type, provider_id, model_id)

    def get_all_models(self, provider_id: str | None = None) -> list[AnyModel]:
        return self._models.get_all_models(provider_id)

    def get_available_of_type(
        self, type: ModelType, provider_id: str | None = None, options: AuthOperationOptions | None = None
    ) -> Awaitable[list[AnyModel]]:
        return self._models.get_available_of_type(type, provider_id, options)

    def get_all_available(
        self, provider_id: str | None = None, options: AuthOperationOptions | None = None
    ) -> Awaitable[list[AnyModel]]:
        return self._models.get_all_available(provider_id, options)

    def check_auth(self, provider_id: str, options: AuthOperationOptions | None = None) -> Awaitable[AuthCheck | None]:
        return self._models.check_auth(provider_id, options)

    async def get_available(
        self, provider_id: str | None = None, options: AuthOperationOptions | None = None
    ) -> list[Model]:
        if provider_id:
            with self._availability_guard:
                self._availability_error_seq += 1
                error_seq = self._availability_error_seq
            try:
                available = await self._models.get_available(provider_id, options)
            except Exception as error:
                unwrapped = _unwrap_spawn_error(error)
                cancel = options.cancel if options is not None else None
                with self._availability_guard:
                    if error_seq == self._availability_error_seq and (cancel is None or not cancel.cancelled):
                        self._availability_error = str(unwrapped)
                raise unwrapped from error
            with self._availability_guard:
                if error_seq == self._availability_error_seq:
                    self._availability_error = None
            return available
        await self._queue_availability_refresh(options.cancel if options is not None else None)
        return self._snapshot.available

    def get_available_snapshot(self) -> list[Model]:
        return self._snapshot.available

    def get_error(self) -> str | None:
        # Pinned epoch: config and composition errors come from one
        # composition pass, and the iteration cannot race a writer's
        # clear()/pop() (the epoch's dicts are never mutated).
        composition = self._composition
        errors: list[str] = []
        config_error = composition.config.get_error()
        if config_error:
            errors.append(config_error)
        for provider_id, error in composition.composition_errors.items():
            errors.append(f'Provider "{provider_id}": {error}')
        availability_error = self._availability_error
        if availability_error:
            errors.append(f"Availability refresh: {availability_error}")
        return "\n\n".join(errors) if errors else None

    def get_registered_provider_config(self, provider_id: str) -> ProviderConfigInput | None:
        return self._composition.extension_providers.get(provider_id)

    def get_registered_provider_ids(self) -> list[str]:
        composition = self._composition
        seen: dict[str, None] = {}
        for provider_id in (*composition.extension_providers, *composition.native_extension_providers):
            seen[provider_id] = None
        return list(seen.keys())

    def get_registered_native_provider(self, provider_id: str) -> Provider | None:
        return self._composition.native_extension_providers.get(provider_id)

    async def get_compatibility_request_config(self, model: Model) -> CompatibilityRequestConfig:
        """Compatibility fallback for ModelRegistry when provider auth is unconfigured."""
        composition = self._composition
        return await resolve_compatibility_request_config(
            model,
            composition.config.get_provider(model.provider),
            composition.extension_providers.get(model.provider),
        )

    def is_using_oauth(self, provider_id: str) -> bool:
        check = self._snapshot.auth.get(provider_id)
        return check is not None and check.type == "oauth"

    def is_using_subscription(self, provider_id: str) -> bool:
        if not self.is_using_oauth(provider_id):
            return False
        provider = self._models.get_provider(provider_id)
        return provider is not None and provider.auth.oauth is not None and provider.auth.oauth.is_subscription is True

    def has_configured_auth(self, provider_id: str) -> bool:
        return provider_id in self._snapshot.configured_providers

    def configured_auth_check(self) -> Callable[[str], bool]:
        """`has_configured_auth` pinned to one availability snapshot, for a
        decision that checks several providers: a refresh landing between two
        checks must not show both the old and the new credentials."""
        configured = self._snapshot.configured_providers
        return configured.__contains__

    # -- auth ------------------------------------------------------------------

    async def get_auth(
        self,
        provider_or_model: str | AnyModel,
        overrides: ModelRuntimeAuthOverrides | None = None,
    ) -> AuthResult | None:
        overrides = overrides if overrides is not None else ModelRuntimeAuthOverrides()
        if isinstance(provider_or_model, str):
            # Auth resolution refreshes an expiring OAuth token, so it stops with the runtime.
            combined = combine_cancel_tokens(overrides.cancel, self._lifetime)
            try:
                return await self._models.get_auth(
                    provider_or_model,
                    AuthResolutionOverrides(
                        api_key=overrides.api_key,
                        env=overrides.env,
                        min_oauth_validity_ms=overrides.min_oauth_validity_ms,
                        cancel=combined.token,
                    ),
                )
            finally:
                combined.cleanup()
        provider = self._models.get_provider(provider_or_model.provider)
        if provider is None:
            return None
        return await self._get_model_auth(provider, provider_or_model, overrides)

    async def _get_model_auth(
        self,
        provider: Provider,
        model: AnyModel,
        overrides: ModelRuntimeAuthOverrides,
    ) -> AuthResult | None:
        """`get_auth`'s Model path against a pinned provider and one pinned
        composition epoch: the auth resolution, the configured headers, and
        the provider the caller will stream with cannot come from different
        composition passes."""
        composition = self._composition
        # Stops with the runtime, as `get_auth`'s string path does; requests come here directly.
        combined = combine_cancel_tokens(overrides.cancel, self._lifetime)
        try:
            resolution = await self._models.get_auth_for_provider(
                provider,
                model,
                AuthResolutionOverrides(
                    api_key=overrides.api_key,
                    env=overrides.env,
                    min_oauth_validity_ms=overrides.min_oauth_validity_ms,
                    cancel=combined.token,
                ),
            )
        finally:
            combined.cleanup()
        if resolution is None:
            return None
        configured_headers = await resolve_configured_model_headers(
            model,
            composition.config.get_provider(model.provider),
            composition.extension_providers.get(model.provider),
            {**(dict(resolution.env) if resolution.env else {}), **(overrides.env or {})},
        )
        return replace(
            resolution,
            auth=replace(resolution.auth, headers=merge_headers(resolution.auth.headers, configured_headers)),
        )

    async def _enqueue_credential_operation(
        self,
        provider_id: str,
        cancel: CancelToken,
        task: Callable[[], Awaitable[Any]],
    ) -> Any:
        """Serialize credential operations per provider. A cancellation before
        the queued task begins rejects with the abort reason; once the task has
        started, its result (or failure) is awaited to completion."""
        with self._credential_operations_guard:
            lock = self._credential_operations.get(provider_id)
            if lock is None:
                # pi's per-provider promise chain; the lock is FIFO.
                lock = self._credential_operations[provider_id] = sync.Lock()

        started = tonio.Event()
        done = tonio.Event()
        outcome = tonio.Result()

        async def _operation() -> None:
            try:
                async with lock:
                    cancel.raise_if_cancelled()
                    started.set()
                    outcome.store(("value", await task()))
            except Exception as error:
                outcome.store(("error", error))
            finally:
                done.set()

        tonio.spawn.without_tracking(_operation())
        # Resumes on started, done *or* abort, whichever comes first: one suspension.
        await tonio.Waiter.any(started, done, cancel.event)
        if cancel.cancelled and not started.is_set() and not done.is_set():
            raise cancel.reason  # type: ignore[misc]
        await done.wait()
        kind, payload = outcome.fetch()
        if kind == "error":
            raise payload
        return payload

    async def _synchronize_credential_state(
        self,
        provider_id: str,
        operation: CredentialSynchronizationOperation,
        credential: Credential | None,
        cancel: CancelToken,
    ) -> None:
        try:
            cancel.raise_if_cancelled()
            self._recompose_provider(provider_id)
            # Read from the epoch that recompose just published, not the
            # working dict a concurrent pass may be rewriting.
            composition_error = self._composition.composition_errors.get(provider_id)
            if composition_error:
                raise Exception(composition_error)
            result = await self._models.refresh(
                ModelsRefreshOptions(allow_network=False, providers=[provider_id], cancel=cancel)
            )
            if result.aborted:
                cancel.raise_if_cancelled()
            refresh_error = result.errors.get(provider_id)
            if refresh_error is not None:
                raise refresh_error
            await self._refresh_provider_availability(provider_id, cancel)
        except Exception as cause:
            raise CredentialSynchronizationError(provider_id, operation, credential, cause=cause)

    async def set_runtime_api_key(
        self,
        provider_id: str,
        api_key: str,
        options: AuthOperationOptions | None = None,
    ) -> None:
        cancel = operation_cancel(options.cancel if options is not None else None)

        async def task() -> None:
            self._credentials.set_runtime_api_key(provider_id, api_key)
            await self._synchronize_credential_state(
                provider_id, "setRuntimeApiKey", ApiKeyCredential(key=api_key), cancel
            )

        await self._enqueue_credential_operation(provider_id, cancel, task)

    async def remove_runtime_api_key(self, provider_id: str, options: AuthOperationOptions | None = None) -> None:
        cancel = operation_cancel(options.cancel if options is not None else None)

        async def task() -> None:
            self._credentials.remove_runtime_api_key(provider_id)
            await self._synchronize_credential_state(provider_id, "removeRuntimeApiKey", None, cancel)

        await self._enqueue_credential_operation(provider_id, cancel, task)

    def settle_credential_writes(self) -> Awaitable[None]:
        """Wait until credential writes already in progress finish, such as an OAuth refresh started by a
        background catalog refresh. Call before the process exits so a rotated token is not lost."""
        return self._credentials.settled()

    def dispose(self) -> Awaitable[None]:
        """Retire this runtime when a session replaces it: its catalog refreshes and auth resolution stop,
        so it starts no new OAuth refresh. The awaitable resolves when credential writes in progress have
        finished. pi-ai finishes and saves an OAuth refresh whose token request has started even when it is
        aborted, so exiting after this does not lose a rotated refresh token (#11692)."""
        writes = self.retire()

        async def settled() -> None:
            for write in writes:
                await write.wait()

        return settled()

    def retire(self) -> tuple[tonio.Event, ...]:
        """`dispose()`'s synchronous half, for a caller that cannot await: stop the runtime and return the
        credential writes in progress, one Event each, set when it ends."""
        # Cancel first, then read the writes. A refresh registers its write before it checks the token
        # under the store's lock, so one that saw "not cancelled" is in what is read here, and any other
        # sends no token request.
        self._lifetime.cancel()
        return self._credentials.pending_modifications()

    def list_credentials(self, options: AuthOperationOptions | None = None) -> Awaitable[list[CredentialInfo]]:
        return self._credentials.list(options)

    def get_provider_auth_status(self, provider_id: str) -> AuthStatus:
        # Pin both epochs once: the answer cannot mix an availability
        # snapshot from one pass with config/extensions from another.
        snapshot = self._snapshot
        composition = self._composition
        if self._credentials.has_runtime_api_key(provider_id):
            return AuthStatus(configured=True, source="runtime")
        # A stored credential owns the provider, so it is configured only when it resolves. A failing
        # `!command` key leaves it unresolved, and requests fail with it (#12164). The source still says
        # that a stored credential exists, so the UI can tell this apart from no credential at all.
        if provider_id in snapshot.stored_providers:
            return AuthStatus(configured=provider_id in snapshot.configured_providers, source="stored")
        configured = configured_request_auth_status(
            composition.config.get_provider(provider_id),
            composition.extension_providers.get(provider_id),
        )
        if configured is not None:
            return configured
        check = snapshot.auth.get(provider_id)
        if check is not None:
            return AuthStatus(configured=True, source="environment", label=check.source)
        return AuthStatus(configured=False)

    # -- streaming -------------------------------------------------------------

    async def _prepare_request[TModel: Model | ImageModel | ClassifierModel, TOptions: ProviderRequestOptions](
        self,
        model: TModel,
        options: TOptions | None,
        default_options: Callable[[], TOptions] = StreamOptions,
    ) -> tuple[Provider, TModel, TOptions]:
        provider = self._models.get_provider(model.provider)
        if provider is None:
            raise ModelsError("provider", f"Unknown provider: {model.provider}")
        # Epoch discipline: auth resolves against the provider pinned above —
        # the one this request will stream with — not a fresh lookup.
        resolution = await self._get_model_auth(
            provider,
            model,
            ModelRuntimeAuthOverrides(
                api_key=options.api_key if options is not None else None,
                env=options.env if options is not None else None,
                cancel=options.cancel if options is not None else None,
            ),
        )
        if resolution is None:
            raise ModelsError("auth", f"Provider is not configured: {model.provider}")

        provider_options = options if options is not None else default_options()
        transform_headers = provider_options.transform_headers
        request_model = replace(model, base_url=resolution.auth.base_url) if resolution.auth.base_url else model
        # pi's `"sessionId" in providerOptions`: the option classes that declare it.
        session_id = (
            provider_options.session_id
            if isinstance(provider_options, (StreamOptions, ClassifierOptions, ImagesOptions))
            else None
        )
        headers = merge_headers(
            merge_headers(get_opencode_session_headers(request_model, session_id), resolution.auth.headers),
            provider_options.headers,
        )
        if transform_headers is not None:
            headers = await transform_headers(headers if headers is not None else {})
        env = (
            {**(dict(resolution.env) if resolution.env else {}), **(provider_options.env or {})}
            if resolution.env or provider_options.env
            else None
        )
        request_options = replace(
            provider_options,
            api_key=provider_options.api_key if provider_options.api_key is not None else resolution.auth.api_key,
            headers=headers,
            env=env,
            transform_headers=None,
        )
        return provider, request_model, request_options

    def stream(self, model: Model, context: Context | TranscriptContext, options: StreamOptions | None = None):
        transcript = normalize_context(context)

        async def setup(stream):
            assert_chat_model(model)
            provider, request_model, request_options = await self._prepare_request(model, options)
            return call_stream_into(provider.stream, request_model, transcript, request_options, into=stream)

        return lazy_stream(model, setup, _cancel_of(options))

    async def complete(self, model: Model, context: Context, options: StreamOptions | None = None):
        return await self.stream(model, context, options).result()

    def stream_simple(
        self, model: Model, context: Context | TranscriptContext, options: SimpleStreamOptions | None = None
    ):
        transcript = normalize_context(context)
        if is_virtual_model(model):
            # Requests outside the agent loop are routed here. Callers sized them before routing, so
            # cap the output budget to the routed model.
            async def route_request(_stream):
                route = await self.resolve_model(
                    model,
                    transcript.messages,
                    reason="direct",
                    thinking_level=options.reasoning if options is not None and options.reasoning else "off",
                    cancel=options.cancel if options is not None else None,
                )
                limit = route.model.max_tokens
                requested = options.max_tokens if options is not None else None
                max_tokens = min(requested, limit) if requested and limit > 0 else requested
                reasoning = None if route.thinking_level == "off" else route.thinking_level
                routed = replace(
                    options if options is not None else SimpleStreamOptions(),
                    max_tokens=max_tokens,
                    reasoning=reasoning,
                )
                if route.model.provider != model.provider:
                    # Caller credentials were resolved for the virtual model's provider. Another provider
                    # resolves its own, so they are not sent to the wrong vendor.
                    routed = replace(routed, api_key=None, headers=None, env=None)
                return self.stream_simple(route.model, context, routed)

            return lazy_stream(model, route_request, _cancel_of(options))

        async def setup(stream):
            assert_chat_model(model)
            provider, request_model, request_options = await self._prepare_request(model, options)
            return call_stream_into(provider.stream_simple, request_model, transcript, request_options, into=stream)

        return lazy_stream(model, setup, _cancel_of(options))

    async def complete_simple(self, model: Model, context: Context, options: SimpleStreamOptions | None = None):
        return await self.stream_simple(model, context, options).result()

    def stream_deferred(self, model: Model, handle: DeferredHandle, options: StreamOptions | None = None):
        async def setup(_stream):
            assert_chat_model(model)
            provider, request_model, request_options = await self._prepare_request(model, options)
            if not getattr(provider, "supports_fetch_deferred", False):
                raise ModelsError("provider", f"Provider {model.provider} does not support deferred responses")
            return provider.fetch_deferred(request_model, handle, request_options)

        return lazy_stream(model, setup, _cancel_of(options))

    async def fetch_deferred(self, model: Model, handle: DeferredHandle, options: StreamOptions | None = None):
        return await self.stream_deferred(model, handle, options).result()

    async def cancel_deferred(self, model: Model, handle: DeferredHandle, options: StreamOptions | None = None) -> None:
        assert_chat_model(model)
        provider, request_model, request_options = await self._prepare_request(model, options)
        if not getattr(provider, "supports_cancel_deferred", False):
            raise ModelsError("provider", f"Provider {model.provider} does not support deferred responses")
        await provider.cancel_deferred(request_model, handle, request_options)

    # -- one-shot operations ---------------------------------------------------

    async def generate_images(
        self, model: ImageModel, context: ImagesContext, options: ImagesOptions | None = None
    ) -> AssistantImages:
        """Image generation with runtime-resolved auth (stored credentials,
        OAuth, runtime API keys, models.json headers). Never raises."""
        try:
            assert_image_model(model)
            provider, request_model, request_options = await self._prepare_request(model, options, ImagesOptions)
            if provider.generate_images is None:
                raise ModelsError("provider", f"Provider {model.provider} does not support image generation")
            return await provider.generate_images(request_model, context, request_options)
        except Exception as error:
            return image_error_result(model, error, _cancelled(options))

    async def classify(
        self, model: ClassifierModel, context: ClassifierContext, options: ClassifierOptions | None = None
    ) -> ClassifierResult:
        """Classification with runtime-resolved auth. Never raises."""
        try:
            assert_classifier_model(model)
            assert_classifier_input_supported(model, context)
            provider, request_model, request_options = await self._prepare_request(model, options, ClassifierOptions)
            if provider.classify is None:
                raise ModelsError("provider", f"Provider {model.provider} does not support classification")
            return await provider.classify(request_model, context, request_options)
        except Exception as error:
            return classifier_error_result(model, error, _cancelled(options))

    # -- lifecycle -------------------------------------------------------------

    async def login(
        self, provider_id: str, type: AuthType, interaction: AuthInteraction, options: LoginOptions | None = None
    ) -> Credential:
        cancel = operation_cancel(interaction.cancel)

        async def task() -> Credential:
            credential = await self._models.login(
                provider_id, type, _CancelBoundInteraction(interaction, cancel), options
            )
            await self._synchronize_credential_state(provider_id, "login", credential, cancel)
            return credential

        return await self._enqueue_credential_operation(provider_id, cancel, task)

    async def logout(self, provider_id: str, options: AuthOperationOptions | None = None) -> None:
        cancel = operation_cancel(options.cancel if options is not None else None)

        async def task() -> None:
            await self._models.logout(provider_id, AuthOperationOptions(cancel=cancel))
            await self._synchronize_credential_state(provider_id, "logout", None, cancel)

        await self._enqueue_credential_operation(provider_id, cancel, task)

    def _request_refresh(self) -> None:
        """Ask for a refresh without racing awaited ones (see __init__ notes)."""
        self._refresh_requested = True
        tonio.spawn.without_tracking(self._drain_refresh_requests())

    async def _drain_refresh_requests(self) -> None:
        if not self._refresh_requested:
            return  # A refresh that started after the request already ran.
        await self.refresh(ModelsRefreshOptions(allow_network=False), _requested_only=True)

    async def refresh(
        self, options: ModelsRefreshOptions | None = None, *, _requested_only: bool = False
    ) -> ModelsRefreshResult:
        options = options if options is not None else ModelsRefreshOptions()
        if options.allow_network is None:
            # pi: `options.allowNetwork ?? this.modelNetworkEnabled`, also when the caller passes
            # other options: an offline runtime does not fetch for a provider-scoped refresh.
            options = replace(options, allow_network=self._model_network_enabled)
        if self._lifetime.cancelled:
            return ModelsRefreshResult(aborted=True, errors={})
        # A catalog refresh resolves (and so refreshes) expired OAuth credentials; it stops with the runtime.
        combined = combine_cancel_tokens(options.cancel, self._lifetime)
        try:
            return await self._run_refresh(replace(options, cancel=combined.token), combined.token, _requested_only)
        finally:
            combined.cleanup()

    async def _run_refresh(
        self, options: ModelsRefreshOptions, cancel: CancelToken, requested_only: bool
    ) -> ModelsRefreshResult:
        if options.providers is not None:
            # Provider-scoped refreshes must interleave freely (pi runs each
            # login/logout synchronization concurrently); cross-refresh
            # consistency comes from the per-provider generation guards.
            config = await ModelConfig.load(self._models_path)
            with self._composition_guard:
                self._config = config
                self._publish_composition()
                for provider_id in dict.fromkeys(options.providers):
                    self._recompose_provider(provider_id)
            result = await self._models.refresh(options)
            errors = dict(result.errors)
            # The catalog is read under the composition guard, as the snapshot
            # update this replaces was, and before the availability guard.
            with self._composition_guard:
                all_models = list(self._models.get_models())
                with self._availability_guard:
                    if options.providers:
                        # pi's checks below supersede an older full pass in the same
                        # synchronous run as this publish. Here they start later, and
                        # that pass could put the old models back in between.
                        self._availability_refresh_seq += 1
                    self._snapshot = replace(
                        self._snapshot,
                        all=all_models,
                        available=_filter_catalog(all_models, self._snapshot.available),
                    )
        else:
            # One full refresh at a time: rebuild, registry refresh and snapshot
            # must see one provider generation (see `_refresh_serial` in __init__).
            async with self._refresh_serial:
                # Requests made before this run starts are satisfied by it; a
                # request landing mid-run sets the flag again and spawns its own
                # drain, which will run after this one releases the lock. A
                # drain that read its request before losing the lock race to a
                # full run re-checks here: its request is already satisfied,
                # and rebuilding again would supersede (cancel) provider
                # refreshes that started after that run returned.
                if requested_only and not self._refresh_requested:
                    return ModelsRefreshResult(aborted=False, errors={})
                self._refresh_requested = False
                config = await ModelConfig.load(self._models_path)
                with self._composition_guard:
                    self._config = config
                    self._rebuild_providers()
                result = await self._models.refresh(options)
                errors = dict(result.errors)
                with self._composition_guard:
                    self._update_model_snapshot()
        if options.providers is not None:

            async def refresh_one_availability(provider_id: str) -> None:
                try:
                    await self._refresh_provider_availability(provider_id, cancel)
                except Exception as error:
                    if not cancel.cancelled:
                        errors[provider_id] = error

            unique_providers = list(dict.fromkeys(options.providers))
            if unique_providers:
                await tonio.map(refresh_one_availability, unique_providers)
        else:
            try:
                await self._queue_availability_refresh(cancel)
            except Exception:
                pass  # Availability errors are recorded by the latest pass; refreshed models remain usable.
        return ModelsRefreshResult(aborted=result.aborted or cancel.cancelled, errors=errors)

    def register_native_provider(self, provider: Provider) -> None:
        if not provider.id.strip():
            raise Exception("Provider id must not be empty.")
        with self._composition_guard:
            self._extension_providers.pop(provider.id, None)
            self._native_extension_providers[provider.id] = provider
            self._recompose_provider(provider.id)
            self._update_model_snapshot()
            self._mark_provisionally_configured(
                provider.id,
                configured_request_auth_status(self._config.get_provider(provider.id), None),
                "oauth" if provider.auth.oauth and not provider.auth.api_key else "api_key",
            )
        self._request_refresh()

    def _mark_provisionally_configured(
        self, provider_id: str, configured_status: AuthStatus | None, auth_type: AuthType
    ) -> None:
        """Mark a newly registered provider as configured when it has a stored
        credential or a configured API key. Availability checks run
        asynchronously, and callers such as initial model selection read the
        snapshot before they finish. The next availability pass replaces this
        entry. Callers hold `_composition_guard`."""
        with self._availability_guard:
            if provider_id not in self._snapshot.stored_providers and not (
                configured_status is not None and configured_status.configured
            ):
                return
            configured_providers = set(self._snapshot.configured_providers) | {provider_id}
            auth = dict(self._snapshot.auth)
            # Never clobber a real check result.
            if not auth.get(provider_id):
                auth[provider_id] = AuthCheck(type=auth_type, source="configured provider")
            self._snapshot = replace(
                self._snapshot,
                auth=auth,
                configured_providers=configured_providers,
                available=[model for model in self._snapshot.all if model.provider in configured_providers],
            )

    def register_provider(self, provider_id: str, config: ProviderConfigInput) -> None:
        with self._composition_guard:
            # Validate the incoming registration on its own, like the legacy registry:
            # a broken re-registration must throw without touching the stored config.
            validate_extension_provider(
                provider_id, self._builtins.get(provider_id), self._config.get_provider(provider_id), config
            )
            self._native_extension_providers.pop(provider_id, None)
            # Re-registration merges defined values over the previous registration and
            # preserves undefined ones, matching the legacy ModelRegistry contract.
            previous = self._extension_providers.get(provider_id)
            effective: ProviderConfigInput = {**(previous or {}), **config}
            self._extension_providers[provider_id] = effective
            self._recompose_provider(provider_id)
            self._update_model_snapshot()
            self._mark_provisionally_configured(
                provider_id,
                configured_request_auth_status(self._config.get_provider(provider_id), effective),
                "oauth" if effective.get("oauth") and not effective.get("apiKey") else "api_key",
            )
        self._request_refresh()

    def unregister_provider(self, provider_id: str) -> None:
        with self._composition_guard:
            self._extension_providers.pop(provider_id, None)
            self._native_extension_providers.pop(provider_id, None)
            self._recompose_provider(provider_id)
            self._update_model_snapshot()
        self._request_refresh()

    def register_virtual_model(self, definition: VirtualModelDefinition) -> None:
        """Register a virtual model under `definition.provider`, which may also
        list physical models or several virtual models. Re-registering the same
        provider and id replaces the virtual model. Raises when the id belongs
        to a physical model of that provider."""
        provider_id, model_id = definition.provider, definition.id
        if not provider_id.strip() or not model_id.strip():
            raise Exception("Virtual model provider and id must not be empty.")
        with self._composition_guard:
            existing = self._models.get_model(provider_id, model_id)
            if existing is not None and not is_virtual_model(existing):
                raise Exception(f"Virtual model {provider_id}/{model_id} conflicts with a physical model.")
            registered = _RegisteredVirtualModel(model=create_virtual_model(definition), route=definition.route)
            self._virtual_models[provider_id] = {**self._virtual_models.get(provider_id, {}), model_id: registered}
            if self._recompose_provider(provider_id) is None:
                with self._availability_guard:
                    if provider_id not in self._snapshot.configured_providers:
                        # A provider of only virtual models needs no credentials. Mark it configured
                        # now: session restore checks auth before the refresh below lands.
                        self._snapshot = replace(
                            self._snapshot,
                            auth={**self._snapshot.auth, provider_id: AuthCheck(type="api_key", source="virtual")},
                            configured_providers=self._snapshot.configured_providers | {provider_id},
                        )
            self._update_model_snapshot()
        self._request_refresh()

    def unregister_virtual_model(self, provider_id: str, model_id: str) -> None:
        with self._composition_guard:
            models = self._virtual_models.get(provider_id)
            if models is None or model_id not in models:
                return
            remaining = {key: entry for key, entry in models.items() if key != model_id}
            if remaining:
                self._virtual_models[provider_id] = remaining
            else:
                del self._virtual_models[provider_id]
            self._recompose_provider(provider_id)
            self._update_model_snapshot()
        self._request_refresh()

    async def resolve_model(
        self,
        model: Model,
        messages: list[Message],
        *,
        reason: ModelRouteReason,
        thinking_level: ModelThinkingLevel,
        cancel: CancelToken | None = None,
        failed: AssistantMessage | None = None,
        state: Any = None,
    ) -> ModelRoute:
        """Ask a virtual model's router for the model and thinking level of one
        request. The router must return a physical catalog model whose provider
        has credentials; the thinking level is clamped to that model. Raises
        when routing fails.

        `previous` reports the latest successful response in `messages`. A
        retry passes the failed response as `failed`; `messages` no longer
        contains it. `state` is the router state stored by the caller, which
        also stores the returned state.
        """
        name = f"Virtual model {model.provider}/{model.id}"
        virtual = self._composition.virtual_models.get(model.provider, {}).get(model.id)
        if virtual is None:
            raise Exception(f"{name} is not registered.")
        latest = find_latest_response(messages)
        previous_model = self.get_physical_model(latest.provider, latest.model) if latest is not None else None
        # A failed routing attempt names the virtual model; there is no physical request to report.
        failed_model = self.get_physical_model(failed.provider, failed.model) if failed is not None else None
        route = await virtual.route(
            ModelRouteRequest(
                model=model,
                thinking_level=thinking_level,
                reason=reason,
                messages=messages,
                previous=(
                    RoutedResponse(model=previous_model, thinking_level=latest.thinking_level)
                    if previous_model is not None and latest is not None
                    else None
                ),
                failed=(
                    FailedRoute(model=failed_model, message=failed, thinking_level=failed.thinking_level)
                    if failed_model is not None and failed is not None
                    else None
                ),
                state=state,
                cancel=cancel,
            )
        )
        target = self.get_physical_model(route.model.provider, route.model.id)
        routed = f"{name} routed to {route.model.provider}/{route.model.id}"
        if target is None:
            raise Exception(f"{routed}, which is not a physical model.")
        if not self.has_configured_auth(target.provider):
            raise Exception(f"{routed}, which has no credentials.")
        return ModelRoute(
            model=target, thinking_level=clamp_thinking_level(target, route.thinking_level), state=route.state
        )

    def get_physical_model(self, provider_id: str, model_id: str) -> Model | None:
        """A catalog chat model that is not virtual."""
        model = self._models.get_model(provider_id, model_id)
        return model if model is not None and not is_virtual_model(model) else None
