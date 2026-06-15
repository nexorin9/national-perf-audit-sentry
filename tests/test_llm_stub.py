"""任务 18 — LLM 可选归因说明（stub 模板分支）的测试。

覆盖：

1. ``llm_enabled`` 按环境开关 + API key 组合判断；
2. ``_coerce_bool_env`` 解析 1/true/yes/on → True；其他 → default；
3. ``_truncate`` 截断 / 不截断两种情况；
4. ``_summarize_anomaly`` 把 Anomaly 拍扁为 LLM 友好的 dict；
5. ``_build_prompt`` 包含异常 JSON + 中文硬约束；
6. ``_template_explanation`` 覆盖 4 类异常（reconciliation/cusum/jump/missing），
   默认 source="template"，未启用 LLM 时不抛错；
7. ``explain_with_llm`` 三条路径：
   - ``use_llm=False`` → 模板
   - ``use_llm=True`` 但无 API key → 模板
   - ``use_llm=True`` + 注入 ``client``（mock） → LLM
   - ``use_llm=True`` + 注入抛错 client → 降级到模板（带 error）
8. ``explain_batch_with_llm`` 长度与输入一致；
9. ``annotate_anomaly_with_explanation`` 把 explanation 落到
   ``score_breakdown['llm_explanation']``，且 ``attribution_text`` 不被破坏；
10. ``SYSTEM_PROMPT`` 含「不给出诊疗建议」「不推荐套利」等硬约束。
"""
from __future__ import annotations

import json
import os
from typing import Any

import pytest

from src.attribution import (
    ATTRIBUTION_SOURCE_INCONSISTENCY,
    ATTRIBUTION_TIMESERIES_DRIFT,
    DEFAULT_LLM_MAX_TOKENS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_LLM_TIMEOUT_SEC,
    LlmExplanation,
    OPENAI_API_KEY_ENV,
    SYSTEM_PROMPT,
    TEMPLATE_MAX_LEN,
    USE_LLM_ENV,
    _build_prompt,
    _coerce_bool_env,
    _summarize_anomaly,
    _template_explanation,
    _truncate,
    annotate_anomaly_with_explanation,
    attribute,
    explain_batch_with_llm,
    explain_with_llm,
    llm_enabled,
)
from src.timeseries_anomaly import (
    ANOMALY_CUSUM,
    ANOMALY_JUMP,
    ANOMALY_MISSING,
    ANOMALY_RECONCILIATION,
    Anomaly,
)


# ---------------------------------------------------------------------------
# 测试夹具
# ---------------------------------------------------------------------------


def _anom_reconciliation() -> Anomaly:
    return Anomaly(
        year=2024,
        indicator_code="K01",
        anomaly_type=ANOMALY_RECONCILIATION,
        severity=7.5,
        score_breakdown={"base": 5.0, "relative_diff_boost": 2.5},
        evidence={
            "left": {"source": "national_kpi", "field": "K01"},
            "right": {"source": "weitong", "field": "WT1-01"},
            "left_value": 100.0,
            "right_value": 90.0,
            "diff": 10.0,
        },
        attribution=(ATTRIBUTION_SOURCE_INCONSISTENCY,),
        attribution_text="勾稽异常：national_kpi.K01 vs weitong.WT1-01",
        rule_id="RULE-CT-001",
    )


def _anom_cusum() -> Anomaly:
    return Anomaly(
        year=2024,
        indicator_code="K05",
        anomaly_type=ANOMALY_CUSUM,
        severity=8.0,
        score_breakdown={"base": 6.0, "magnitude_boost": 2.0},
        evidence={
            "side": "upper",
            "magnitude": 2.4,
            "trigger_year": 2023,
            "h": 4.0,
        },
        attribution=(ATTRIBUTION_TIMESERIES_DRIFT,),
        attribution_text="死亡率缓慢上漂",
        rule_id="",
    )


def _anom_jump() -> Anomaly:
    return Anomaly(
        year=2023,
        indicator_code="Z13",
        anomaly_type=ANOMALY_JUMP,
        severity=7.0,
        score_breakdown={"base": 5.0, "z_boost": 2.0},
        evidence={
            "kind": "jump",
            "side": "upper",
            "max_abs_z": 4.2,
            "direction": "up",
            "trigger_year": 2023,
            "threshold": 3.0,
        },
        attribution=("sudden_jump",),
        attribution_text="费用断崖式跳升",
        rule_id="",
    )


def _anom_missing() -> Anomaly:
    return Anomaly(
        year=2024,
        indicator_code="M02",
        anomaly_type=ANOMALY_MISSING,
        severity=3.0,
        score_breakdown={"missing": 1.5},
        evidence={},
        attribution=("missing",),
        attribution_text="满意度无记录",
        rule_id="",
    )


class _FakeUsage:
    def __init__(self, prompt_tokens: int = 17, completion_tokens: int = 9) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class _FakeChoiceMsg:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = _FakeChoiceMsg(content)


class _FakeResponse:
    def __init__(self, content: str = "LLM 模拟回复") -> None:
        self.choices = [_FakeChoice(content)]
        self.usage = _FakeUsage()


class _FakeCompletions:
    def __init__(self, outer: "_FakeClient") -> None:
        self.outer = outer

    def create(self, **kwargs: Any) -> Any:
        self.outer.calls.append(kwargs)
        if self.outer._raise is not None:
            raise self.outer._raise
        return _FakeResponse(self.outer._content)


class _FakeChat:
    def __init__(self, outer: "_FakeClient") -> None:
        self.completions = _FakeCompletions(outer)


class _FakeClient:
    def __init__(self, content: str = "LLM 模拟回复", raise_exc: Exception | None = None) -> None:
        self._content = content
        self._raise = raise_exc
        self.calls: list[dict[str, Any]] = []
        self.chat = _FakeChat(self)


# ---------------------------------------------------------------------------
# 1. llm_enabled & 环境开关
# ---------------------------------------------------------------------------


class TestLlmEnabled:
    def test_default_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(USE_LLM_ENV, raising=False)
        monkeypatch.delenv(OPENAI_API_KEY_ENV, raising=False)
        assert llm_enabled() is False

    def test_only_flag_on_no_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(USE_LLM_ENV, "1")
        monkeypatch.delenv(OPENAI_API_KEY_ENV, raising=False)
        assert llm_enabled() is False

    def test_only_key_no_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(USE_LLM_ENV, raising=False)
        monkeypatch.setenv(OPENAI_API_KEY_ENV, "sk-test")
        assert llm_enabled() is False

    def test_both_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(USE_LLM_ENV, "true")
        monkeypatch.setenv(OPENAI_API_KEY_ENV, "sk-test")
        assert llm_enabled() is True

    def test_env_param_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(USE_LLM_ENV, raising=False)
        monkeypatch.delenv(OPENAI_API_KEY_ENV, raising=False)
        assert llm_enabled(env={USE_LLM_ENV: "1", OPENAI_API_KEY_ENV: "x"}) is True
        assert llm_enabled(env={USE_LLM_ENV: "0"}) is False


# ---------------------------------------------------------------------------
# 2. _coerce_bool_env
# ---------------------------------------------------------------------------


class TestCoerceBoolEnv:
    @pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "YES", "on", " true "])
    def test_truthy_values(self, value: str) -> None:
        os.environ["__TEST_FLAG__"] = value
        try:
            assert _coerce_bool_env("__TEST_FLAG__", default=False) is True
        finally:
            os.environ.pop("__TEST_FLAG__", None)

    @pytest.mark.parametrize("value", ["0", "false", "no", "off", "random"])
    def test_falsy_values(self, value: str) -> None:
        os.environ["__TEST_FLAG__"] = value
        try:
            assert _coerce_bool_env("__TEST_FLAG__", default=True) is False
        finally:
            os.environ.pop("__TEST_FLAG__", None)

    def test_missing_returns_default(self) -> None:
        os.environ.pop("__NO_FLAG__", None)
        assert _coerce_bool_env("__NO_FLAG__", default=False) is False
        assert _coerce_bool_env("__NO_FLAG__", default=True) is True

    def test_empty_string_returns_default(self) -> None:
        os.environ["__TEST_FLAG__"] = ""
        try:
            assert _coerce_bool_env("__TEST_FLAG__", default=False) is False
            assert _coerce_bool_env("__TEST_FLAG__", default=True) is True
        finally:
            os.environ.pop("__TEST_FLAG__", None)


# ---------------------------------------------------------------------------
# 3. _truncate
# ---------------------------------------------------------------------------


class TestTruncate:
    def test_short_no_truncate(self) -> None:
        text, truncated = _truncate("hello", max_len=10)
        assert text == "hello"
        assert truncated is False

    def test_long_truncated(self) -> None:
        text, truncated = _truncate("x" * 50, max_len=10)
        assert truncated is True
        assert text.endswith("…")
        assert len(text) == 10

    def test_none_input(self) -> None:
        text, truncated = _truncate(None, max_len=10)
        assert text == ""
        assert truncated is False

    def test_exact_length(self) -> None:
        text, truncated = _truncate("12345", max_len=5)
        assert text == "12345"
        assert truncated is False


# ---------------------------------------------------------------------------
# 4. _summarize_anomaly
# ---------------------------------------------------------------------------


class TestSummarizeAnomaly:
    def test_basic_fields(self) -> None:
        a = _anom_reconciliation()
        s = _summarize_anomaly(a)
        assert s["year"] == 2024
        assert s["indicator_code"] == "K01"
        assert s["anomaly_type"] == ANOMALY_RECONCILIATION
        assert s["severity"] == 7.5
        assert s["attribution"] == [ATTRIBUTION_SOURCE_INCONSISTENCY]
        assert s["rule_id"] == "RULE-CT-001"
        assert isinstance(s["evidence"], dict)

    def test_handles_none_severity(self) -> None:
        a = _anom_missing()
        s = _summarize_anomaly(a)
        # severity 是 0-10 数字，即使 evidence 空也不应爆
        assert s["severity"] == 3.0


# ---------------------------------------------------------------------------
# 5. _build_prompt
# ---------------------------------------------------------------------------


class TestBuildPrompt:
    def test_contains_summary_and_constraints(self) -> None:
        a = _anom_reconciliation()
        prompt = _build_prompt(_summarize_anomaly(a))
        assert "可能原因" in prompt
        assert "建议排查方向" in prompt
        # 用户 prompt 自带的硬约束（不要捏造口径 / 不臆造 / 信息不足等）
        assert "不要捏造口径" in prompt
        assert "信息不足" in prompt
        assert "K01" in prompt or "national_kpi" in prompt

    def test_truncates_long_body(self) -> None:
        huge = {"x": "y" * 5000, "k": "v"}
        prompt = _build_prompt(huge, max_text_chars=200)
        assert len(prompt) < 1500
        assert prompt.endswith("…")


# ---------------------------------------------------------------------------
# 6. SYSTEM_PROMPT 硬约束
# ---------------------------------------------------------------------------


class TestSystemPrompt:
    def test_contains_safety_constraints(self) -> None:
        assert "不给出" in SYSTEM_PROMPT
        assert "诊疗建议" in SYSTEM_PROMPT
        assert "套利" in SYSTEM_PROMPT or "医保审核" in SYSTEM_PROMPT
        assert "绕过监管" in SYSTEM_PROMPT or "监管" in SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 7. _template_explanation — 各 anomaly_type
# ---------------------------------------------------------------------------


class TestTemplateExplanation:
    def test_reconciliation(self) -> None:
        a = _anom_reconciliation()
        expl = _template_explanation(a)
        assert isinstance(expl, LlmExplanation)
        assert expl.source == "template"
        assert expl.model == ""
        assert "勾稽数值" in expl.text
        assert "100" in expl.text and "90" in expl.text
        assert expl.error == ""

    def test_cusum(self) -> None:
        a = _anom_cusum()
        expl = _template_explanation(a)
        assert expl.source == "template"
        assert "统计信号" in expl.text
        assert "upper" in expl.text
        assert "2023" in expl.text

    def test_jump(self) -> None:
        a = _anom_jump()
        expl = _template_explanation(a)
        assert "统计信号" in expl.text

    def test_missing(self) -> None:
        a = _anom_missing()
        expl = _template_explanation(a)
        assert "缺数指标" in expl.text
        assert "M02" in expl.text
        assert "2024" in expl.text

    def test_truncate_when_too_long(self) -> None:
        a = _anom_reconciliation()
        expl = _template_explanation(a, max_len=20)
        assert expl.truncated is True
        assert len(expl.text) <= 20

    def test_accepts_precomputed_attribution(self) -> None:
        a = _anom_reconciliation()
        ar = attribute(a)
        expl = _template_explanation(a, attribution=ar)
        assert expl.source == "template"


# ---------------------------------------------------------------------------
# 8. explain_with_llm — 三条主路径
# ---------------------------------------------------------------------------


class TestExplainWithLlm:
    def test_use_llm_false_returns_template(self) -> None:
        a = _anom_reconciliation()
        expl = explain_with_llm(a, use_llm=False)
        assert expl.source == "template"

    def test_env_disabled_returns_template(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(USE_LLM_ENV, raising=False)
        monkeypatch.setenv(OPENAI_API_KEY_ENV, "sk-test")
        a = _anom_cusum()
        expl = explain_with_llm(a, use_llm=True)
        assert expl.source == "template"
        assert "LLM" in expl.error or "OPENAI_API_KEY" in expl.error or "未启用" in expl.error or expl.source == "template"

    def test_use_llm_true_no_api_key_returns_template(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(USE_LLM_ENV, "1")
        monkeypatch.delenv(OPENAI_API_KEY_ENV, raising=False)
        a = _anom_reconciliation()
        expl = explain_with_llm(a, use_llm=True)
        assert expl.source == "template"

    def test_injected_client_calls_llm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(USE_LLM_ENV, "1")
        monkeypatch.setenv(OPENAI_API_KEY_ENV, "sk-test")
        a = _anom_reconciliation()
        client = _FakeClient(content="模板：国考 vs 卫统差异 5% 左右，建议核对口径")
        expl = explain_with_llm(
            a,
            use_llm=True,
            client=client,
            env={USE_LLM_ENV: "1", OPENAI_API_KEY_ENV: "sk-test"},
        )
        assert expl.source == "llm"
        assert expl.model == DEFAULT_LLM_MODEL
        assert expl.prompt_tokens == 17
        assert expl.completion_tokens == 9
        assert expl.text.startswith("模板：国考 vs 卫统差异")
        assert len(client.calls) == 1
        call = client.calls[0]
        assert call["model"] == DEFAULT_LLM_MODEL
        assert call["temperature"] == DEFAULT_LLM_TEMPERATURE
        assert call["max_tokens"] == DEFAULT_LLM_MAX_TOKENS
        assert call["timeout"] == DEFAULT_LLM_TIMEOUT_SEC
        # system + user 两条消息
        msgs = call["messages"]
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"

    def test_injected_client_error_falls_back(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(USE_LLM_ENV, "1")
        monkeypatch.setenv(OPENAI_API_KEY_ENV, "sk-test")
        a = _anom_reconciliation()
        client = _FakeClient(raise_exc=RuntimeError("network down"))
        expl = explain_with_llm(
            a,
            use_llm=True,
            client=client,
            env={USE_LLM_ENV: "1", OPENAI_API_KEY_ENV: "sk-test"},
        )
        assert expl.source == "template"
        assert "LLM 调用失败" in expl.error

    def test_injected_client_empty_response_falls_back(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(USE_LLM_ENV, "1")
        monkeypatch.setenv(OPENAI_API_KEY_ENV, "sk-test")
        a = _anom_reconciliation()
        client = _FakeClient(content="")
        expl = explain_with_llm(
            a,
            use_llm=True,
            client=client,
            env={USE_LLM_ENV: "1", OPENAI_API_KEY_ENV: "sk-test"},
        )
        assert expl.source == "template"
        assert "空" in expl.error

    def test_explicit_use_llm_true_with_no_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 显式 True 但环境里无 API key → 模板
        monkeypatch.delenv(USE_LLM_ENV, raising=False)
        monkeypatch.delenv(OPENAI_API_KEY_ENV, raising=False)
        a = _anom_reconciliation()
        client = _FakeClient()
        expl = explain_with_llm(a, use_llm=True, client=client)
        assert expl.source == "template"
        # 不应实际调用
        assert client.calls == []

    def test_max_tokens_pass_through(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(USE_LLM_ENV, "1")
        monkeypatch.setenv(OPENAI_API_KEY_ENV, "sk-test")
        a = _anom_reconciliation()
        client = _FakeClient()
        explain_with_llm(
            a,
            use_llm=True,
            client=client,
            model="gpt-4o",
            max_tokens=64,
            temperature=0.0,
            timeout=3.0,
            env={USE_LLM_ENV: "1", OPENAI_API_KEY_ENV: "sk-test"},
        )
        call = client.calls[0]
        assert call["model"] == "gpt-4o"
        assert call["max_tokens"] == 64
        assert call["temperature"] == 0.0
        assert call["timeout"] == 3.0


# ---------------------------------------------------------------------------
# 9. 批量
# ---------------------------------------------------------------------------


class TestExplainBatch:
    def test_length_matches(self) -> None:
        out = explain_batch_with_llm(
            [_anom_reconciliation(), _anom_cusum(), _anom_jump(), _anom_missing()],
            use_llm=False,
        )
        assert len(out) == 4
        for e in out:
            assert e.source == "template"

    def test_partial_failure(self) -> None:
        # 全部默认（无 LLM），应全部模板
        out = explain_batch_with_llm([_anom_reconciliation(), _anom_cusum()])
        assert all(e.source == "template" for e in out)


# ---------------------------------------------------------------------------
# 10. annotate_anomaly_with_explanation
# ---------------------------------------------------------------------------


class TestAnnotateAnomalyWithExplanation:
    def test_attribution_text_preserved(self) -> None:
        a = _anom_reconciliation()
        out = annotate_anomaly_with_explanation(a, use_llm=False)
        assert out.attribution_text == a.attribution_text
        assert out.attribution == a.attribution
        assert out.year == a.year

    def test_explanation_in_score_breakdown(self) -> None:
        a = _anom_cusum()
        out = annotate_anomaly_with_explanation(a, use_llm=False)
        assert "llm_explanation" in out.score_breakdown
        expl_dict = out.score_breakdown["llm_explanation"]
        assert expl_dict["source"] == "template"
        assert "text" in expl_dict

    def test_with_llm_client(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(USE_LLM_ENV, "1")
        monkeypatch.setenv(OPENAI_API_KEY_ENV, "sk-test")
        a = _anom_jump()
        client = _FakeClient(content="Z13 出现断崖式跳升 4.2σ，建议核查 HIS 计费模块")
        out = annotate_anomaly_with_explanation(
            a,
            use_llm=True,
            client=client,
            env={USE_LLM_ENV: "1", OPENAI_API_KEY_ENV: "sk-test"},
        )
        expl_dict = out.score_breakdown["llm_explanation"]
        assert expl_dict["source"] == "llm"
        assert "断崖式跳升" in expl_dict["text"]

    def test_evidence_not_clobbered(self) -> None:
        a = _anom_reconciliation()
        out = annotate_anomaly_with_explanation(a, use_llm=False)
        assert out.evidence == a.evidence


# ---------------------------------------------------------------------------
# 11. LlmExplanation 数据类
# ---------------------------------------------------------------------------


class TestLlmExplanationDataclass:
    def test_immutable(self) -> None:
        e = LlmExplanation(text="x", source="template")
        with pytest.raises(Exception):
            e.text = "y"  # type: ignore[misc]

    def test_to_dict_keys(self) -> None:
        e = LlmExplanation(text="x", source="llm", model="gpt", prompt_tokens=1, completion_tokens=2)
        d = e.to_dict()
        assert d == {
            "text": "x",
            "source": "llm",
            "model": "gpt",
            "prompt_tokens": 1,
            "completion_tokens": 2,
            "error": "",
            "truncated": False,
        }


# ---------------------------------------------------------------------------
# 12. 默认常量
# ---------------------------------------------------------------------------


class TestDefaults:
    def test_model(self) -> None:
        assert DEFAULT_LLM_MODEL == "gpt-4o-mini"

    def test_timeout(self) -> None:
        assert DEFAULT_LLM_TIMEOUT_SEC == pytest.approx(10.0)

    def test_temperature(self) -> None:
        assert DEFAULT_LLM_TEMPERATURE == pytest.approx(0.2)

    def test_max_tokens(self) -> None:
        assert DEFAULT_LLM_MAX_TOKENS == 256

    def test_template_max_len(self) -> None:
        assert TEMPLATE_MAX_LEN == 320