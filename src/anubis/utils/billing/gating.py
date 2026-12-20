# src/anubis/utils/billing/gating.py

"""Resolve a request's subscription tier and Stripe customer, and gate capability.

These are pure helpers (no FastAPI, no Stripe network calls) that read the user
dictionary produced by the auth dependencies and answer three questions the
request path needs before doing billable work:

1. Is this an anonymous user? Anonymous users are ALWAYS the free tier and can
   never subscribe, so tier resolution short-circuits for them.
2. What tier is this user, resolved defensively (any corrupt value ⇒ free)?
3. What is the user's Stripe customer id, if any (anonymous users have none)?

The FastAPI dependency that turns a capability failure into an HTTP 402/403 lives
in ``src/api/webapp.py``; keeping the logic here makes it unit-testable and reused
by both the message path and the webhook/tier-sync path.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone, UTC
from enum import StrEnum
from typing import Any, Iterable, Mapping

from src.anubis.utils.billing.tiers import (
    MeterAllotment,
    SubscriptionTier,
    TierCapability,
    UsageMeter,
    tier_allotment_for_meter,
    tier_from_value,
    tier_has_capability,
)
from src.anubis.utils.context import GlobalContext


def is_anonymous_user(user: Mapping[str, Any] | None) -> bool:
    """Return whether ``user`` is an ephemeral anonymous (Supabase) sign-in.

    Anonymous users are created via ``sign_in_anonymously`` and carry
    ``is_anonymous: true``; they have no Auth0 account, no email, and no Stripe
    customer. Absent that flag, a user with neither an email nor a Stripe customer
    id is also treated as anonymous so a paid capability can never leak to one.
    """
    if not user:
        return True
    if user.get("is_anonymous") is True:
        return True
    app_metadata = user.get("app_metadata") or {}
    has_email = bool(user.get("email"))
    has_customer = bool(resolve_stripe_customer_id(user))
    has_subscription = bool(app_metadata.get("subscription_status"))
    return not (has_email or has_customer or has_subscription)


def resolve_stripe_customer_id(
    user: Mapping[str, Any] | None,
) -> str | None:
    """Return the user's Stripe customer id from ``app_metadata``, if present.

    Tolerates the historically inconsistent locations the id has been written to
    (``stripe_customer_id``, ``customer_dict.id``, ``customer.id``) so existing
    records keep working while new signups use the canonical ``stripe_customer_id``.
    Returns ``None`` for anonymous users, which makes Stripe meter reporting a no-op.
    """
    if not user:
        return None
    app_metadata = user.get("app_metadata") or {}
    # The customer recorded for the configured key's Stripe mode wins over the
    # mode-less legacy fields (see src/anubis/utils/billing/stripe_mode.py).
    from src.anubis.utils.billing.stripe_mode import (
        STRIPE_MODE_LIVE,
        customer_id_for_current_mode,
        current_stripe_mode,
        is_never_charged_account,
    )

    # The administrator account is never charged: in live mode the
    # administrator has no customer, so every meter report is a no-op.
    if current_stripe_mode() == STRIPE_MODE_LIVE and is_never_charged_account(user):
        return None
    current_mode_customer_id = customer_id_for_current_mode(app_metadata)
    if current_mode_customer_id:
        return current_mode_customer_id
    canonical = app_metadata.get("stripe_customer_id")
    if canonical:
        return str(canonical)
    customer_dict = app_metadata.get("customer_dict") or {}
    if customer_dict.get("id"):
        return str(customer_dict["id"])
    legacy_customer = app_metadata.get("customer") or {}
    if isinstance(legacy_customer, Mapping) and legacy_customer.get("id"):
        return str(legacy_customer["id"])
    return None


def resolve_metering_user_id(user: Mapping[str, Any] | None) -> str | None:
    """Return a stable identifier for attributing usage to this user.

    Auth0 users carry a top-level ``user_id``. Anonymous users are a fresh
    Supabase sign-in per request, but the auth layer stamps a stable hashed-IP
    identifier into ``identities[0].user_id`` — that is the only durable handle
    for tracking an anonymous visitor's month-to-date usage, so free-tier
    allotment gating and ``api_metrics`` rows key on the same value.
    """
    if not user:
        return None
    top_level_user_id = user.get("user_id")
    if top_level_user_id:
        return str(top_level_user_id)
    identities = user.get("identities") or []
    if identities and isinstance(identities[0], Mapping):
        identity_user_id = identities[0].get("user_id")
        if identity_user_id:
            return str(identity_user_id)
    fallback_id = user.get("id")
    return str(fallback_id) if fallback_id else None


def resolve_tier(user: Mapping[str, Any] | None) -> SubscriptionTier:
    """Resolve the user's subscription tier, hard-pinning anonymous users to free.

    For authenticated users the tier is read from
    ``app_metadata.subscription_status.tier`` (kept in sync by the Stripe webhook),
    falling back to a top-level ``app_metadata.tier`` and finally to free. Any
    unknown or malformed value coerces to free via ``tier_from_value``.

    Two exemptions exist. The administrator account always resolves to
    ``ADMINISTRATOR_TIER`` (see ``is_tier_exempt_administrator``), and an account
    listed in ``TIER_EXEMPT_ACCOUNT_IDENTIFIERS`` always resolves to
    ``TIER_EXEMPT_ACCOUNT_TIER`` (see ``is_tier_exempt_account``).
    """
    if is_anonymous_user(user):
        return SubscriptionTier.FREE
    if is_tier_exempt_administrator(user):
        return ADMINISTRATOR_TIER
    if is_tier_exempt_account(user):
        return TIER_EXEMPT_ACCOUNT_TIER
    app_metadata = (user or {}).get("app_metadata") or {}
    subscription_status = app_metadata.get("subscription_status") or {}
    stored_tier = subscription_status.get("tier") or app_metadata.get("tier")
    return tier_from_value(stored_tier)


# The tier the administrator account always holds, whatever Stripe recorded.
ADMINISTRATOR_TIER = SubscriptionTier.PREMIUM


def is_tier_exempt_administrator(user: Mapping[str, Any] | None) -> bool:
    """Return whether ``user`` is the administrator account, exempt from tier gating.

    The administrator account (``ADMIN_USER_ID`` / ``ADMIN_ACCOUNT_EMAIL``) is
    never charged, so in live Stripe mode the administrator account has no
    Stripe customer and can never hold a subscription: the stored tier of the
    administrator account fell to free when the Pro trial ended on 2026-11-30,
    and ``POST /speak`` refused the administrator account with 403 in
    production and in development. Evan's decision (2026-12-06): the
    administrator account is exempt and always resolves to
    ``ADMINISTRATOR_TIER``.

    The email address must be verified, so an unverified sign-up that claims
    the administrator email address through another identity provider gains
    no paid capability.
    """
    from src.anubis.utils.billing.stripe_mode import is_never_charged_account

    if not user or user.get("email_verified") is not True:
        return False
    return is_never_charged_account(user)


# The tier an account listed in TIER_EXEMPT_ACCOUNT_IDENTIFIERS always holds,
# whatever Stripe recorded.
TIER_EXEMPT_ACCOUNT_TIER = SubscriptionTier.PREMIUM

# The configured TIER_EXEMPT_ACCOUNT_IDENTIFIERS list, read once per process
# because resolve_tier runs on every gated request.
_tier_exempt_account_identifiers_cache: dict[str, str] = {}


def _tier_exempt_account_identifiers() -> str:
    """Return the configured ``TIER_EXEMPT_ACCOUNT_IDENTIFIERS`` list."""
    if "configured" not in _tier_exempt_account_identifiers_cache:
        context = GlobalContext()
        _tier_exempt_account_identifiers_cache["configured"] = str(
            getattr(context, "tier_exempt_account_identifiers", None) or ""
        )
    return _tier_exempt_account_identifiers_cache["configured"]


def is_tier_exempt_account(user: Mapping[str, Any] | None) -> bool:
    """Return whether ``user`` is listed in ``TIER_EXEMPT_ACCOUNT_IDENTIFIERS``.

    A listed account always resolves to ``TIER_EXEMPT_ACCOUNT_TIER`` and so
    passes every HTTP 403 tier-capability gate without holding a subscription.
    The list exists for the ``free_key`` account
    (``free_key@neuralnexus.site``), whose API key drives the Minecraft
    companion: the Pro subscription of the ``free_key`` account was canceled,
    the stored tier fell to free, and ``POST /speak`` refused the Minecraft
    companion with 403 on 2026-12-06, so the avatar on the Minecraft server went
    silent. Evan's decision (2026-12-06): the ``free_key`` account is allowed
    free usage.

    ``TIER_EXEMPT_ACCOUNT_IDENTIFIERS`` grants capabilities only. Listing the
    same account in ``UNRESTRICTED_METERED_ACCOUNT_IDENTIFIERS`` as well lifts
    the HTTP 402 allotment refusal and the HTTP 429 token rate limit; the two
    lists stay separate so an unrestricted demonstration account can still
    demonstrate the tier the demonstration account really holds.

    Matching follows ``is_unrestricted_metered_account``: a verified email
    address, the prefixed ``auth0|<subject>`` user id, or the bare subject.
    Anonymous requesters and unverified email addresses never match.
    """
    return is_unrestricted_metered_account(user, _tier_exempt_account_identifiers())


def user_has_capability(
    user: Mapping[str, Any] | None, capability: TierCapability
) -> bool:
    """Return whether the user's resolved tier unlocks ``capability``."""
    return tier_has_capability(resolve_tier(user), capability)


def resolve_pay_per_use_enabled(user: Mapping[str, Any] | None) -> bool:
    """Return whether this user may bill overage past a meter's monthly allotment.

    The decision follows the expected-behavior matrix in
    ``_METERING_FEATURE_TESTING.md``: a user *without* a payment method is
    hard-limited at the allotment, while a user *with* a payment method bills
    pay-per-use overage until the period resets — and premium users may
    explicitly disable pay-per-use to cap their own spend.

    Resolution order:

    1. An explicit ``app_metadata.pay_per_use_enabled`` boolean (written by the
       ``/set_pay_per_use`` endpoint, which verifies a payment method exists
       before allowing ``true``) always wins.
    2. Absent an explicit flag, pay-per-use is inferred from the cached
       subscription status: ``"active"`` means Stripe has successfully invoiced
       the customer (or completed a checkout that collected a payment method),
       so overage is billable. ``"trialing"`` deliberately does NOT infer
       pay-per-use — a trial started without a payment method must be limited
       at the allotment, matching "free trial ending without payment ⇒ free".
    3. Anonymous users can never bill overage.
    """
    if is_anonymous_user(user):
        return False
    app_metadata = (user or {}).get("app_metadata") or {}
    explicit_flag = app_metadata.get("pay_per_use_enabled")
    if isinstance(explicit_flag, bool):
        return explicit_flag
    subscription_status = app_metadata.get("subscription_status") or {}
    return subscription_status.get("status") == "active"


def exhausted_allotment_block_reason(
    tier: SubscriptionTier,
    meter: UsageMeter,
    month_to_date_usage: int,
    pay_per_use_enabled: bool,
    estimated_request_tokens: int = 0,
    allotment_override: MeterAllotment | None = None,
) -> str | None:
    """Return a human-readable refusal reason when usage must be blocked, else ``None``.

    Pure decision logic shared by every metered endpoint (messages, uploads):

    * A tier without an allotment for ``meter`` is not decided here — the
      capability gate (``enforce_tier_capability``) is the authority for
      dimensions a tier lacks entirely.
    * Usage plus the estimated cost of THIS request under the monthly
      allotment is allowed. ``estimated_request_tokens`` is the pre-call
      estimate of the request's INPUT tokens (the measured system prompt,
      user text, image patches, analysis passes), so a request whose input
      alone would cross the allotment is refused before anything is spent
      (with an estimate of zero this reduces to the plain usage check).
    * Output tokens are deliberately NOT part of the gate: total input may
      not exceed the remaining allotment, but a request whose input fits may
      overshoot the allotment through its OUTPUT exactly once per period —
      ``month_to_date_usage`` records actual TOTAL tokens (input plus
      output), so the request that crossed the allotment is honored and the
      next request is blocked here.
    * Usage at or past the allotment is allowed only when pay-per-use is
      enabled (which requires a payment method on file), because only then can
      the Stripe graduated metered price actually bill the overage. Otherwise
      the request is refused until the period resets, the user adds a payment
      method and enables pay-per-use, or the user upgrades tiers.
    * ``allotment_override`` carries a trial-aware allotment
      (``resolve_effective_monthly_allotment``) when the caller has one, so a
      user inside a free-trial window keeps the trial allotment after
      changing tiers; without an override the tier's plain allotment governs.
    """
    allotment = (
        allotment_override
        if allotment_override is not None
        else tier_allotment_for_meter(tier, meter)
    )
    if allotment is None:
        return None
    estimated_request_tokens = max(0, estimated_request_tokens)
    if month_to_date_usage + estimated_request_tokens < allotment.monthly_allotment:
        return None
    if pay_per_use_enabled:
        return None
    meter_display_name = meter.value.replace("_", " ")
    # When usage alone is still under the allotment, the ESTIMATE is what
    # crosses the line — say so, or a user with visible remaining budget will
    # not understand why a large request was refused.
    estimate_prefix = ""
    if month_to_date_usage < allotment.monthly_allotment and estimated_request_tokens:
        estimate_prefix = (
            f"This request's input is estimated at {estimated_request_tokens:,} "
            f"{meter_display_name}, which would exceed your remaining allotment. "
        )
    if tier == SubscriptionTier.FREE:
        return (
            f"{estimate_prefix}"
            f"Your free-tier monthly allotment of "
            f"{allotment.monthly_allotment:,} {meter_display_name} is exhausted. "
            "Subscribe to a paid tier, or add a payment method and enable "
            "pay-per-use, to continue this month."
        )
    return (
        f"{estimate_prefix}"
        f"Your {tier.value}-tier monthly allotment of "
        f"{allotment.monthly_allotment:,} {meter_display_name} is exhausted. "
        "Add a payment method and enable pay-per-use (POST /set_pay_per_use) "
        "to bill overage, or wait for the monthly reset."
    )


def parse_metering_bypass_identifiers(
    configured_identifiers: str | Iterable[str] | None,
) -> frozenset[str]:
    """Normalize a configured bypass list into a comparable identifier set.

    Accepts the raw environment-variable form (one string, entries separated by
    commas and/or newlines, blanks and ``#`` comment lines ignored) or an
    already-split iterable. Entries are casefolded because the anonymous
    identifiers are hex SHA-256 digests that are easy to paste in uppercase,
    and a digest that silently fails to match would look like the bypass is
    broken rather than mistyped.
    """
    if not configured_identifiers:
        return frozenset()
    if isinstance(configured_identifiers, str):
        candidate_entries: Iterable[str] = configured_identifiers.replace(
            "\n", ","
        ).split(",")
    else:
        candidate_entries = configured_identifiers
    return frozenset(
        entry.strip().casefold()
        for entry in candidate_entries
        if entry and entry.strip() and not entry.strip().startswith("#")
    )


def is_admin_metering_bypass(
    user: Mapping[str, Any] | None,
    admin_user_id: str | None,
    additional_bypass_identifiers: str | Iterable[str] | None = None,
) -> bool:
    """Return whether this requester bypasses metering as a testing account.

    The admin testing account (``GlobalContext.admin_user_id``, environment
    variable ``ADMIN_USER_ID``) skips BOTH enforcement (402/429) and metering
    writes (Stripe meter events, ``api_metrics`` rows) so testing never
    pollutes real usage. Every other user — anonymous and unsubscribed
    included — stays metered. Keyed on ``resolve_metering_user_id`` because
    that is the same identity that enforcement and usage attribution key on.

    ``additional_bypass_identifiers``
    (``GlobalContext.admin_metering_bypass_identifiers``, environment variable
    ``ADMIN_METERING_BYPASS_IDENTIFIERS``) extends the same bypass to a list of
    identifiers rather than a single one. Its purpose is anonymous testing:
    ``admin_user_id`` holds one Auth0 user id, but an anonymous requester has
    no account — the only durable handle is the hashed IP that
    ``resolve_metering_user_id`` reads out of ``identities[0].user_id``, and a
    tester exercising the anonymous path from several source addresses (direct,
    VPN on, VPN off) presents a different hash each time. Listing those hashes
    here lets the anonymous flows be driven past the free-tier allotment
    without minting real usage.

    Both inputs empty means nobody bypasses, which is the intended production
    posture: leave ``ADMIN_METERING_BYPASS_IDENTIFIERS`` unset there, because
    any identifier on this list is an unmetered, unenforced requester.
    """
    metering_user_id = resolve_metering_user_id(user)
    if metering_user_id is None:
        return False
    # ``ADMIN_USER_ID`` holds the bare subject while an Auth0 account carries
    # ``auth0|<subject>``, so both identifiers are compared without the
    # identity-provider prefix.
    administrator_subject = _subject_without_identity_provider(admin_user_id)
    if administrator_subject and administrator_subject == (
        _subject_without_identity_provider(metering_user_id)
    ):
        return True
    return metering_user_id.casefold() in parse_metering_bypass_identifiers(
        additional_bypass_identifiers
    )


def _subject_without_identity_provider(user_id: Any) -> str:
    """Return ``user_id`` without an identity-provider prefix such as ``auth0|``."""
    return str(user_id or "").strip().split("|")[-1].casefold()


def _has_verified_administrator_email(
    user: Mapping[str, Any] | None, admin_account_email: str | None
) -> bool:
    """Return whether ``user`` holds the verified ``ADMIN_ACCOUNT_EMAIL`` address."""
    administrator_email = str(admin_account_email or "").strip().casefold()
    if not administrator_email or not user or user.get("email_verified") is not True:
        return False
    return str(user.get("email") or "").strip().casefold() == administrator_email


def is_dev_metered_enforcement_bypass(
    user: Mapping[str, Any] | None,
    configured_identifiers: str | Iterable[str] | None,
    dev_mode: str | None,
) -> bool:
    """Return whether this requester skips enforcement but stays fully metered.

    Backs ``GlobalContext.dev_metered_enforcement_bypass_identifiers``
    (environment variable ``DEV_METERED_ENFORCEMENT_BYPASS_IDENTIFIERS``), whose
    entries are the same kind of identifier
    ``ADMIN_METERING_BYPASS_IDENTIFIERS`` takes — for an anonymous tester, the
    hashed IP that ``resolve_metering_user_id`` reads out of
    ``identities[0].user_id``.

    The list is honored ONLY when ``GlobalContext.dev`` is ``TRUE``. Gating on
    the development flag rather than trusting the list alone means a hashed IP
    left behind in a shared or copied environment file cannot turn into an
    unenforced production requester; in production the entries are inert.
    """
    if str(dev_mode or "").strip().upper() != "TRUE":
        return False
    bypass_identifiers = parse_metering_bypass_identifiers(configured_identifiers)
    if not bypass_identifiers:
        return False
    metering_user_id = resolve_metering_user_id(user)
    if metering_user_id is None:
        return False
    return metering_user_id.casefold() in bypass_identifiers


def is_unrestricted_anonymous_messaging_avatar(
    user: Mapping[str, Any] | None,
    assistant_id: str | None,
    configured_identifiers: str | Iterable[str] | None,
) -> bool:
    """Return whether this anonymous request may message ``assistant_id`` unenforced.

    Backs ``GlobalContext.unrestricted_anonymous_messaging_avatar_identifiers``
    (environment variable ``UNRESTRICTED_ANONYMOUS_MESSAGING_AVATAR_IDENTIFIERS``),
    a list of avatar (assistant) identifiers set aside for public demonstration.
    An anonymous visitor messaging one of those avatars skips ENFORCEMENT ONLY —
    the HTTP 402 exhausted-allotment refusal and the HTTP 429 token rate limit —
    while every turn is still metered to Stripe and to ``api_metrics``, so the
    demonstration's cost stays visible in exactly the places real usage appears.

    Two deliberate scoping decisions:

    * The exemption is keyed on the AVATAR, not on the requester, because a
      demonstration avatar answers visitors whose hashed IP cannot be enumerated
      in advance — which is what
      ``DEV_METERED_ENFORCEMENT_BYPASS_IDENTIFIERS`` requires.
    * The exemption applies ONLY to anonymous requesters
      (``is_anonymous_user``). An authenticated account that aimed at a listed
      avatar would otherwise convert a demonstration avatar into unlimited free
      messaging for a real, subscribable customer.

    Unlike the development bypass this list is honored in production, since a
    public demonstration only exists there; an empty list means nobody is exempt.
    """
    if not assistant_id:
        return False
    if not is_anonymous_user(user):
        return False
    unrestricted_avatar_identifiers = parse_metering_bypass_identifiers(
        configured_identifiers
    )
    if not unrestricted_avatar_identifiers:
        return False
    return str(assistant_id).strip().casefold() in unrestricted_avatar_identifiers


def is_unrestricted_metered_account(
    user: Mapping[str, Any] | None,
    configured_identifiers: str | Iterable[str] | None,
) -> bool:
    """Return whether this account is exempt from every usage restriction.

    Backs ``GlobalContext.unrestricted_metered_account_identifiers``
    (environment variable ``UNRESTRICTED_METERED_ACCOUNT_IDENTIFIERS``), the
    accounts set aside for demonstrating and testing the product. A listed
    account is UNCAPPED WITHIN THE TIER the account holds: the HTTP 402
    exhausted-allotment refusal and the HTTP 429 token rate limit stop applying,
    so usage may run past the allotment indefinitely. The tier itself is NOT
    changed and no capability is granted — the HTTP 403 tier-capability gate
    still applies in full, so a listed account on the free tier is refused
    uploads exactly like any other free-tier account and reaches uploads by
    changing tier, which a listed account is free to do at any time. Every token
    is still metered to Stripe and to ``api_metrics``, so the cost of the
    demonstration stays visible in the customer portal, in
    ``/verify_subscription_status`` and in the streamed usage frames.

    Three spellings are accepted for one account, each for a reason:

    * The EMAIL ADDRESS is the preferred entry and the only durable one. Auth0
      mints a new user id whenever an account is deleted and signs up again, so a
      list keyed only on a user id stops matching the moment either account is
      recreated — and stops matching silently, which is the failure this function
      is written to avoid. The email address is honored only when
      ``email_verified`` is true, so an unverified account claiming a listed
      address cannot inherit the exemption.
    * The PREFIXED user id (``auth0|<subject>``) is what
      ``resolve_metering_user_id`` returns for an authenticated account, and is
      therefore the spelling every other metering identifier list uses.
    * The BARE subject is the spelling ``GlobalContext.admin_user_id`` and every
      avatar-ownership check use, because those read
      ``identities[0]["user_id"]``.

    Accepting both user-id spellings is not defensive clutter: the two forms are
    already live side by side, and comparing the two forms directly kept
    ``is_admin_metering_bypass`` from matching the configured ``admin_user_id``
    until 2026-12-15.

    Anonymous requesters are excluded outright. An anonymous requester carries no
    email address and a per-request identity; the exemptions written for
    anonymous traffic are ``admin_metering_bypass_identifiers``,
    ``dev_metered_enforcement_bypass_identifiers`` and
    ``unrestricted_anonymous_messaging_avatar_identifiers``.

    Unlike the development bypass this list is honored in production, which is
    the whole purpose: a demonstration account has to work against the deployed
    API, which runs with ``DEV`` set to ``FALSE``. An empty list means nobody is
    exempt, which is the intended default.
    """
    if is_anonymous_user(user):
        return False
    unrestricted_account_identifiers = parse_metering_bypass_identifiers(
        configured_identifiers
    )
    if not unrestricted_account_identifiers:
        return False

    candidate_identifiers: list[Any] = []
    # An email address is trusted as an identifier only once Auth0 has verified
    # the address, because an unverified address is chosen freely at signup.
    if (user or {}).get("email_verified") is True:
        candidate_identifiers.append((user or {}).get("email"))
    candidate_identifiers.append(resolve_metering_user_id(user))
    identities = (user or {}).get("identities") or []
    if identities and isinstance(identities[0], Mapping):
        candidate_identifiers.append(identities[0].get("user_id"))

    # A blank candidate must never match a blank list entry; the parse above
    # already drops blank entries, and this guard covers the other direction.
    return any(
        str(candidate).strip().casefold() in unrestricted_account_identifiers
        for candidate in candidate_identifiers
        if candidate and str(candidate).strip()
    )


@dataclass(frozen=True)
class MeteringBypass:
    """Which of the two halves of metering a requester skips.

    Metering is two independent mechanisms, and testing needs them separable:

    * ENFORCEMENT — the HTTP 402 exhausted-allotment refusal and the HTTP 429
      token rate limit, both of which stop a request before the model runs.
    * METERING WRITES — the Stripe meter event and the ``api_metrics`` row that
      record what the request consumed.

    The admin testing account and ``ADMIN_METERING_BYPASS_IDENTIFIERS`` skip
    BOTH, so that traffic never enters either ledger.
    ``DEV_METERED_ENFORCEMENT_BYPASS_IDENTIFIERS`` skips ENFORCEMENT ONLY: an
    anonymous tester driven past the 200,000-token free-tier allotment keeps
    messaging, while every turn is still reported to Stripe and to
    ``api_metrics``, so the customer portal, ``/verify_subscription_status`` and
    the SSE usage frames all keep advancing off the same numbers. Skipping the
    writes instead is what freezes reported usage while messaging continues,
    which is indistinguishable from the API and the portal having fallen out of
    sync.

    ``UNRESTRICTED_ANONYMOUS_MESSAGING_AVATAR_IDENTIFIERS`` also skips
    ENFORCEMENT ONLY, on the same terms, but is granted per demonstration avatar
    to anonymous visitors rather than per tester identifier, and is honored in
    production. ``unrestricted_anonymous_messaging_avatar`` records which of the
    enforcement-only paths granted the exemption, so a client can tell a
    demonstration avatar's unlimited traffic apart from a developer's bypass.

    ``UNRESTRICTED_METERED_ACCOUNT_IDENTIFIERS`` is the third enforcement-only
    mode: granted per ACCOUNT rather than per tester identifier or per avatar,
    and honored in production. A listed account is UNCAPPED WITHIN ITS TIER — the
    allotment and the rate limit stop applying — while the tier itself is
    untouched, so the tier still decides which capabilities exist and the account
    changes tier to reach a different feature set like any other customer. The
    cost still lands in both ledgers.
    """

    skips_enforcement: bool = False
    skips_metering_writes: bool = False
    unrestricted_anonymous_messaging_avatar: bool = False
    unrestricted_metered_account: bool = False

    def usage_response_fields(self) -> dict[str, bool]:
        """Return the bypass flags to surface on usage payloads.

        Empty for an ordinary metered requester, so the flags appear only when
        something really was bypassed. The modes get distinct keys because a
        client reading ``admin_metering_bypass`` must keep meaning "these tokens
        were never recorded anywhere", and because an unrestricted demonstration
        account and unlimited anonymous traffic to a demonstration avatar are
        standing production arrangements rather than a tester's temporary
        exemption. A client showing a usage bar reads
        ``unrestricted_metered_account`` to know that a spent allotment is not a
        wall for this account and must not be rendered as one.

        The branches are ordered most specific first, so an exemption is never
        reported under the vaguer ``admin_enforcement_bypass`` key.
        """
        response_fields: dict[str, bool] = {}
        if self.skips_metering_writes:
            response_fields["admin_metering_bypass"] = True
        elif self.unrestricted_metered_account:
            response_fields["unrestricted_metered_account"] = True
        elif self.unrestricted_anonymous_messaging_avatar:
            response_fields["unrestricted_anonymous_messaging_avatar"] = True
        elif self.skips_enforcement:
            response_fields["admin_enforcement_bypass"] = True
        return response_fields


def resolve_metering_bypass(
    user: Mapping[str, Any] | None,
    context: Any | None = None,
    assistant_id: str | None = None,
) -> MeteringBypass:
    """Resolve how much of metering this requester skips.

    One place reads the five configured inputs
    (``UNRESTRICTED_METERED_ACCOUNT_IDENTIFIERS``, ``ADMIN_USER_ID``,
    ``ADMIN_METERING_BYPASS_IDENTIFIERS``,
    ``DEV_METERED_ENFORCEMENT_BYPASS_IDENTIFIERS``,
    ``UNRESTRICTED_ANONYMOUS_MESSAGING_AVATAR_IDENTIFIERS``) so every enforcement
    site and every metering-write site decides from the same answer.

    Order of resolution, where an identifier appears on more than one list: the
    mode that PRESERVES BOTH LEDGERS wins, so the unrestricted-account list is
    checked first. An account is placed on that list precisely so the cost of
    demonstrating the product keeps landing in Stripe and in ``api_metrics``, and
    letting the full admin bypass capture the same account would silently stop
    both writes — the one outcome that list exists to prevent. Among the
    remaining modes the broader bypass still wins, so the full admin bypass is
    checked before the two enforcement-only lists rather than depending on
    evaluation order. In practice no identifier collides today: the
    unrestricted-account list matches authenticated accounts only, while the
    admin and development lists hold anonymous hashed network addresses.

    ``assistant_id`` is the avatar this request is aimed at, which only the
    message paths know; omitting it simply leaves the per-avatar demonstration
    exemption out of the answer, so a caller that has no avatar in hand (an
    upload, a usage display) behaves exactly as before.
    """
    context = context or GlobalContext()
    # Read defensively, exactly as the avatar list is read below: the unit tests
    # pass a hand-built context double, and a double written before this field
    # existed must not raise.
    if is_unrestricted_metered_account(
        user,
        getattr(context, "unrestricted_metered_account_identifiers", None),
    ):
        return MeteringBypass(
            skips_enforcement=True,
            skips_metering_writes=False,
            unrestricted_metered_account=True,
        )
    if is_admin_metering_bypass(
        user,
        context.admin_user_id,
        context.admin_metering_bypass_identifiers,
    ) or _has_verified_administrator_email(
        user, getattr(context, "admin_account_email", None)
    ):
        return MeteringBypass(skips_enforcement=True, skips_metering_writes=True)
    if is_dev_metered_enforcement_bypass(
        user,
        context.dev_metered_enforcement_bypass_identifiers,
        context.dev,
    ):
        return MeteringBypass(skips_enforcement=True, skips_metering_writes=False)
    if is_unrestricted_anonymous_messaging_avatar(
        user,
        assistant_id,
        getattr(context, "unrestricted_anonymous_messaging_avatar_identifiers", None),
    ):
        return MeteringBypass(
            skips_enforcement=True,
            skips_metering_writes=False,
            unrestricted_anonymous_messaging_avatar=True,
        )
    return MeteringBypass()


def resolve_usage_period_anchor(user: Mapping[str, Any] | None) -> datetime | None:
    """Return the user's personal usage-period anchor, if one has been written.

    ``app_metadata.usage_period_anchor`` is an ISO-8601 UTC timestamp written at
    tier upgrade (and at first checkout), marking the instant the local usage
    window restarted so the new tier begins with a fresh allotment. Parsed
    defensively: any missing or malformed value yields ``None`` and the period
    falls back to the environment-configured default.
    """
    if not user:
        return None
    app_metadata = user.get("app_metadata") or {}
    raw_anchor = app_metadata.get("usage_period_anchor")
    if not raw_anchor or not isinstance(raw_anchor, str):
        return None
    try:
        anchor = datetime.fromisoformat(raw_anchor.replace("Z", "+00:00"))
    except ValueError:
        return None
    if anchor.tzinfo is None:
        anchor = anchor.replace(tzinfo=UTC)
    return anchor.astimezone(UTC)


_TIER_ORDER: dict[SubscriptionTier, int] = {
    SubscriptionTier.FREE: 0,
    SubscriptionTier.PRO: 1,
    SubscriptionTier.PREMIUM: 2,
}


@dataclass(frozen=True)
class TierChangePlan:
    """How one tier change must be executed, per the retained/cleared usage rules.

    * Upgrades take effect immediately (the user is paying for more right now):
      subscription items are swapped at once and the local usage window restarts
      (``reset_usage_period_anchor``) so the new tier starts with a fresh
      allotment — "usage cleared on upgrade".
    * Downgrades take effect at the period end via a Stripe Subscription
      Schedule: the user already paid for the higher tier through the period, so
      both Stripe billing and local allotment gating keep the higher tier until
      the boundary — "unused allotment continues on downgrade".
    """

    direction: str  # "upgrade" | "downgrade"
    swap_items_immediately: bool
    schedule_change_at_period_end: bool
    reset_usage_period_anchor: bool


def plan_tier_change(
    current_tier: SubscriptionTier,
    target_tier: SubscriptionTier,
    currently_trialing: bool = False,
) -> TierChangePlan:
    """Return the execution plan for moving from ``current_tier`` to ``target_tier``.

    Same-tier "changes" are the caller's responsibility to reject before
    planning; this function only orders the tiers (free < pro < premium).

    ``currently_trialing`` changes the usage-window rule: a tier change during
    an active free trial NEVER resets the usage window — the trial allotment
    and the new tier share one usage counter (usage up to the trial allotment
    stays free within the trial window; usage past the allotment follows the
    new tier's rules). Direction timing is unchanged: upgrades swap items
    immediately, downgrades schedule at the boundary (the trial end, when
    trialing).
    """
    if _TIER_ORDER[target_tier] > _TIER_ORDER[current_tier]:
        return TierChangePlan(
            direction="upgrade",
            swap_items_immediately=True,
            schedule_change_at_period_end=False,
            reset_usage_period_anchor=not currently_trialing,
        )
    return TierChangePlan(
        direction="downgrade",
        swap_items_immediately=False,
        schedule_change_at_period_end=True,
        reset_usage_period_anchor=False,
    )


class SubscribeAction(StrEnum):
    """What POST /subscribe must do for the caller's current subscription state."""

    START_CHECKOUT = "start_checkout"
    CHANGE_TIER = "change_tier"
    REACTIVATE = "reactivate"
    REACTIVATE_AND_CHANGE_TIER = "reactivate_and_change_tier"
    NO_CHANGE_REQUIRED = "no_change_required"


_LIVE_SUBSCRIPTION_STATUSES = ("active", "trialing", "past_due")


def plan_subscribe_action(
    current_status: str | None,
    current_tier: SubscriptionTier,
    requested_tier: SubscriptionTier,
    cancel_at_period_end: bool,
    has_pending_downgrade_schedule: bool,
) -> SubscribeAction:
    """Decide what POST /subscribe does — the single subscription entry point.

    Pure decision logic (unit-testable without Stripe):

    * No live subscription (``current_status`` outside active/trialing/
      past_due, including ``None`` and fully canceled) → start a Checkout
      session for the requested tier.
    * Live subscription with a pending period-end cancellation or a scheduled
      downgrade → reactivate (undo the pending change); when the requested
      tier also differs from the current tier, follow the reactivation with a
      tier change in the same call.
    * Live subscription on a different tier → change tier (the logic formerly
      exposed as POST /change_subscription_tier).
    * Live subscription already on the requested tier with nothing pending →
      nothing to do (the endpoint answers 200 with an explanatory message,
      not an error).
    """
    if current_status not in _LIVE_SUBSCRIPTION_STATUSES:
        return SubscribeAction.START_CHECKOUT
    has_pending_change = cancel_at_period_end or has_pending_downgrade_schedule
    if has_pending_change:
        if requested_tier == current_tier:
            return SubscribeAction.REACTIVATE
        return SubscribeAction.REACTIVATE_AND_CHANGE_TIER
    if requested_tier == current_tier:
        return SubscribeAction.NO_CHANGE_REQUIRED
    return SubscribeAction.CHANGE_TIER


def subscription_has_pending_downgrade_schedule(
    subscription: Mapping[str, Any] | None,
) -> bool:
    """Return whether a Stripe subscription has a pending schedule attached.

    Stripe may return ``schedule`` as a string id, an expanded dict, or omit /
    null it when none is attached. Any truthy value means a pending change
    (typically a scheduled downgrade) that POST /subscribe should reactivate.
    """
    if not subscription:
        return False
    schedule = subscription.get("schedule")
    if not schedule:
        return False
    if isinstance(schedule, dict):
        return bool(schedule.get("id"))
    return True


@dataclass(frozen=True)
class TrialContext:
    """An account's free-trial grant, written when the trial subscription is created.

    ``trial_tier`` is the tier whose allotments the trial granted (pro for the
    signup trial); ``trial_end`` is when the trial window closes. The context
    survives tier changes during the trial — the whole point is that changing
    tiers must not forfeit (or double) the trial allotment.
    """

    trial_tier: SubscriptionTier
    trial_end: datetime


def resolve_trial_context(user: Mapping[str, Any] | None) -> TrialContext | None:
    """Parse ``app_metadata.trial_context`` defensively; ``None`` when absent/corrupt.

    The shape written at trial creation is
    ``{"tier": "pro", "trial_end": <epoch seconds>}``. Anonymous users never
    have a trial context.
    """
    if not user:
        return None
    app_metadata = user.get("app_metadata") or {}
    raw_trial_context = app_metadata.get("trial_context")
    if not isinstance(raw_trial_context, Mapping):
        return None
    raw_trial_end = raw_trial_context.get("trial_end")
    try:
        trial_end = datetime.fromtimestamp(int(raw_trial_end), tz=UTC)
    except (TypeError, ValueError, OSError):
        return None
    return TrialContext(
        trial_tier=tier_from_value(raw_trial_context.get("tier")),
        trial_end=trial_end,
    )


@dataclass(frozen=True)
class CanceledTierContext:
    """The paid tier a customer held when their subscription ended mid-period.

    Written by the ``customer.subscription.deleted`` webhook (the event a refund
    or any immediate cancellation produces) so the period the customer already
    paid for is not silently forfeited when they resubscribe before it ends:

    * ``canceled_tier`` — the tier the ended subscription represented.
    * ``period_end`` — when the paid-for period would have closed; every rule
      below is inert once ``now`` passes this instant, so the context expires on
      its own and the allotment resets as usual at the period boundary.
    * ``previous_usage_period_anchor`` — the usage window the customer was
      counting against before the cancellation, restored on a resubscribe to the
      same or a lower tier so accrued usage is retained rather than re-granted.
    """

    canceled_tier: SubscriptionTier
    period_end: datetime
    previous_usage_period_anchor: datetime | None


def resolve_canceled_tier_context(
    user: Mapping[str, Any] | None,
) -> CanceledTierContext | None:
    """Parse ``app_metadata.canceled_tier_context`` defensively; ``None`` when absent.

    The shape written at cancellation is ``{"tier": "premium", "period_end":
    <epoch seconds>, "previous_usage_period_anchor": "<ISO-8601 UTC>"}``. Any
    missing or malformed record yields ``None``, which degrades to the plain
    tier allotment — never to a larger one — so a corrupt value cannot grant
    budget the customer did not pay for.
    """
    if not user:
        return None
    app_metadata = user.get("app_metadata") or {}
    raw_context = app_metadata.get("canceled_tier_context")
    if not isinstance(raw_context, Mapping):
        return None
    try:
        period_end = datetime.fromtimestamp(int(raw_context.get("period_end")), tz=UTC)
    except (TypeError, ValueError, OSError):
        return None
    previous_anchor: datetime | None = None
    raw_previous_anchor = raw_context.get("previous_usage_period_anchor")
    if isinstance(raw_previous_anchor, str) and raw_previous_anchor:
        try:
            parsed_anchor = datetime.fromisoformat(
                raw_previous_anchor.replace("Z", "+00:00")
            )
        except ValueError:
            parsed_anchor = None
        if parsed_anchor is not None:
            if parsed_anchor.tzinfo is None:
                parsed_anchor = parsed_anchor.replace(tzinfo=UTC)
            previous_anchor = parsed_anchor.astimezone(UTC)
    return CanceledTierContext(
        canceled_tier=tier_from_value(raw_context.get("tier")),
        period_end=period_end,
        previous_usage_period_anchor=previous_anchor,
    )


def canceled_tier_allotment_floor_applies(
    tier: SubscriptionTier,
    canceled_tier_context: CanceledTierContext | None,
    now: datetime | None = None,
) -> bool:
    """Return whether a canceled paid tier still guarantees this user's allotment floor.

    The floor is what makes "resubscribing within the same pay period retains
    the allotment you already paid for" true, and it deliberately applies in
    exactly one situation — the customer is back on a paid tier no higher than
    the one they paid for, inside the period they paid for:

    * ``tier`` is ``free`` → the floor never applies. A refunded customer who
      has not resubscribed drops to the plain free-tier allotment immediately,
      which is the whole point of refunding.
    * ``tier`` ranks ABOVE ``canceled_tier`` (paid pro, resubscribed premium) →
      the floor never applies. That is an upgrade, and upgrades start a fresh
      window with the new tier's own allotment.
    * ``now`` at or past ``period_end`` → the floor never applies. The paid-for
      period is over and the allotment resets as usual.
    """
    if canceled_tier_context is None:
        return False
    if tier == SubscriptionTier.FREE:
        return False
    now = now or datetime.now(UTC)
    if now >= canceled_tier_context.period_end:
        return False
    return _TIER_ORDER[tier] <= _TIER_ORDER[canceled_tier_context.canceled_tier]


def resolve_effective_monthly_allotment(
    tier: SubscriptionTier,
    meter: UsageMeter,
    trial_context: TrialContext | None,
    now: datetime | None = None,
    canceled_tier_context: CanceledTierContext | None = None,
) -> MeterAllotment | None:
    """Return the allotment governing ``meter`` for a user, trial- and refund-aware.

    Outside a trial window and with no retained paid period this is exactly
    ``tier_allotment_for_meter``. Two contexts can raise it, and each acts only
    as a FLOOR — the larger of the candidate allotments wins per meter, so a
    context can never shrink a budget:

    * ``trial_context`` — inside the trial window (``now < trial_end``) the user
      keeps the trial tier's allotment alongside the current tier's, because
      changing tiers during a trial retains the trial allotment on one shared
      usage counter. pro-trial → premium keeps premium's larger allotments where
      premium grants more; pro-trial → free keeps the pro trial allotments until
      the trial ends.
    * ``canceled_tier_context`` — a customer who paid for a period, had the
      subscription ended mid-period (a refund), and resubscribed to the same or
      a lower tier inside that period keeps the allotment they paid for until
      the period closes. See ``canceled_tier_allotment_floor_applies`` for the
      exact conditions; a customer still on the free tier after a refund is
      deliberately NOT covered and gets the plain free allotment at once.
    """
    now = now or datetime.now(UTC)
    effective_allotment = tier_allotment_for_meter(tier, meter)

    def apply_floor(candidate_tier: SubscriptionTier) -> None:
        nonlocal effective_allotment
        candidate_allotment = tier_allotment_for_meter(candidate_tier, meter)
        if candidate_allotment is None:
            return
        if (
            effective_allotment is None
            or candidate_allotment.monthly_allotment
            > effective_allotment.monthly_allotment
        ):
            effective_allotment = candidate_allotment

    if trial_context is not None and now < trial_context.trial_end:
        apply_floor(trial_context.trial_tier)
    if canceled_tier_allotment_floor_applies(tier, canceled_tier_context, now):
        assert canceled_tier_context is not None
        apply_floor(canceled_tier_context.canceled_tier)
    return effective_allotment


def plan_resubscribe_usage_window(
    resubscribed_tier: SubscriptionTier,
    canceled_tier_context: CanceledTierContext | None,
    now: datetime | None = None,
) -> datetime | None:
    """Return the usage-period anchor a resubscribe must write, or ``None`` for "now".

    Completing checkout normally restarts the local usage window at that
    instant. Resubscribing inside a period the customer already paid for is the
    exception, and the direction decides which way it goes:

    * Same or LOWER tier than the canceled one (paid premium → resubscribed pro,
      or premium → premium) — the customer is not buying more than they already
      bought, so the window they were counting against is RESTORED and accrued
      usage carries over. Paired with the allotment floor in
      ``resolve_effective_monthly_allotment``, that customer keeps the canceled
      tier's limits for the remainder of the period.
    * HIGHER tier than the canceled one (paid pro → resubscribed premium) — that
      is an upgrade, so limits and usage both reset to zero: the anchor moves to
      ``now`` like any other upgrade.
    * No retained period (context absent or expired) — ``now``, the ordinary
      first-checkout behavior.

    Returning ``None`` means "anchor at the current instant"; a datetime means
    "restore this anchor".
    """
    now = now or datetime.now(UTC)
    if not canceled_tier_allotment_floor_applies(
        resubscribed_tier, canceled_tier_context, now
    ):
        return None
    assert canceled_tier_context is not None
    return canceled_tier_context.previous_usage_period_anchor


def customer_has_payment_method(
    customer_document: Mapping[str, Any] | None,
    payment_methods: list[Mapping[str, Any]] | None = None,
) -> bool:
    """Return whether a retrieved Stripe customer has any payment method on file.

    Checks the customer's ``invoice_settings.default_payment_method`` and legacy
    ``default_source`` first, then falls back to a non-empty payment-method list
    (from ``PaymentMethod.list``). Pure logic so the pay-per-use endpoint's
    payment-method requirement is unit-testable without Stripe.
    """
    customer_document = customer_document or {}
    invoice_settings = customer_document.get("invoice_settings") or {}
    if invoice_settings.get("default_payment_method"):
        return True
    if customer_document.get("default_source"):
        return True
    return bool(payment_methods)


def resolve_use_adapter_inference(
    user: Mapping[str, Any] | None, adapter_requested: bool
) -> bool:
    """Return whether this turn should use adapter inference and billing.

    Adapter inference is a Premium-only capability. When the client passes
    ``adapter=True`` but the user is not Premium (including anonymous and free
    tiers), this returns ``False`` so the request falls back to standard
    inference and ``messaging_tokens`` metering without raising an error.
    """
    if not adapter_requested:
        return False
    return resolve_tier(user) == SubscriptionTier.PREMIUM
