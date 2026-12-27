"""Deterministic multi-tenant long-context agent trace generator for KV-cache benchmarks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentTurn:
    turn_id: str
    tenant_id: str
    phase: str  # "cold" | "hot" | "evict_fill" | "return_after_evict" | "verify"
    prompt: str
    approx_tokens: int


def _build_tenant_prefix(tenant_idx: int, target_words: int = 6000) -> str:
    """Build a unique ~8k-token enterprise agent system + tool + runbook prefix per tenant."""
    company = f"TenantCorp_{tenant_idx:02d}"
    region = ["NA", "EMEA", "APAC", "LATAM"][tenant_idx % 4]
    lines = [
        f"You are the enterprise operations agent for {company} ({region}).",
        "Answer each user query in one concise sentence using only the policy and ledger below.",
        f"=== {company} POLICY & LEDGER ===",
    ]
    # Unique deterministic records per tenant so prefixes do NOT collide across tenants
    i = 0
    word_count = sum(len(x.split()) for x in lines)
    while word_count < target_words:
        i += 1
        code = f"T{tenant_idx:02d}-ACC-{i:04d}"
        amt = 1200 + ((tenant_idx * 97 + i * 31) % 8500)
        sla = 4 + ((tenant_idx + i) % 20)
        entry = (
            f"Record {code}: customer={company}_Unit_{i:03d}, region={region}, "
            f"monthly_arr_usd={amt}, sla_hours={sla}, tier=enterprise, "
            f"owner=csm_{(tenant_idx + i) % 12:02d}, notes=verified_audit_pack_{tenant_idx}_{i}."
        )
        lines.append(entry)
        word_count += len(entry.split())
    return "\n".join(lines) + "\n\n"


def build_multitenant_workload(
    num_tenants: int = 5,
    target_words: int = 6000,
) -> list[AgentTurn]:
    """Generate a deterministic multi-tenant trace that exercises:
    1. Cold prefill (Tenant 0, Turn 1)
    2. Hot same-tenant prefix reuse (Tenant 0, Turn 2)
    3. Multi-tenant GPU KV pressure (Tenants 1..N-1) to evict Tenant 0 from GPU HBM
    4. Return to Tenant 0 after eviction (tests GPU HBM miss vs LMCache CPU RAM hit)
    """
    prefixes = {t: _build_tenant_prefix(t, target_words=target_words) for t in range(num_tenants)}

    def make_turn(tid: str, tenant: int, phase: str, question: str) -> AgentTurn:
        prompt = prefixes[tenant] + f"User: {question}\nAssistant:"
        approx_tok = int(len(prompt.split()) * 1.35)
        return AgentTurn(tid, f"tenant_{tenant:02d}", phase, prompt, approx_tok)

    turns: list[AgentTurn] = [
        make_turn("t0_cold", 0, "cold", "What is the monthly_arr_usd for Record T00-ACC-0005?"),
        make_turn("t0_hot_1", 0, "hot", "What is the sla_hours for Record T00-ACC-0010?"),
        make_turn("t0_hot_2", 0, "hot", "Who is the owner for Record T00-ACC-0015?"),
    ]

    # Cycle through other tenants to fill/evict GPU KV cache
    for t in range(1, num_tenants):
        turns.append(
            make_turn(
                f"t{t}_evict",
                t,
                "evict_fill",
                f"What is the monthly_arr_usd for Record T{t:02d}-ACC-0003?",
            )
        )

    # Return to Tenant 0 (and Tenant 1) after GPU KV eviction
    turns.extend(
        [
            make_turn(
                "t0_return_1",
                0,
                "return_after_evict",
                "What is the monthly_arr_usd for Record T00-ACC-0020?",
            ),
            make_turn(
                "t0_return_2",
                0,
                "return_after_evict",
                "What is the sla_hours for Record T00-ACC-0025?",
            ),
            make_turn(
                "t1_return_1",
                1,
                "return_after_evict",
                "What is the monthly_arr_usd for Record T01-ACC-0008?",
            ),
        ]
    )
    return turns


def build_verify_turn(target_words: int = 6000) -> AgentTurn:
    """Untimed tenant-2 check after eviction. Not part of the timed workload."""
    prompt = _build_tenant_prefix(2, target_words=target_words) + (
        "User: What is the sla_hours for Record T02-ACC-0012?\nAssistant:"
    )
    return AgentTurn(
        "t2_verify",
        "tenant_02",
        "verify",
        prompt,
        int(len(prompt.split()) * 1.35),
    )
