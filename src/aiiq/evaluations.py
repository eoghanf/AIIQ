from dataclasses import dataclass


@dataclass(frozen=True)
class Evaluation:
    name: str
    field: str
    description: str
    url_path: str


INTELLIGENCE_EVALUATIONS: tuple[Evaluation, ...] = (
    Evaluation(
        "GDPval-AA v2",
        "gdpval_normalized",
        "Agentic real-world work tasks, (Elo-500)/2000",
        "/evaluations/gdpval-aa",
    ),
    Evaluation(
        "Terminal-Bench v2.1",
        "terminalbench_v2_1",
        "Agentic coding & terminal use",
        "/evaluations/terminalbench-v2-1",
    ),
    Evaluation(
        "τ³-Banking",
        "tau_banking",
        "Agentic tool use",
        "/evaluations/tau3-banking",
    ),
    Evaluation(
        "AA-LCR",
        "lcr",
        "Long context reasoning",
        "/evaluations/artificial-analysis-long-context-reasoning",
    ),
    Evaluation(
        "AA-Omniscience Accuracy",
        "omniscience_accuracy",
        "Knowledge",
        "/evaluations/omniscience",
    ),
    Evaluation(
        "AA-Omniscience Non-Hallucination Rate",
        "omniscience_non_hallucination_rate",
        "1 - hallucination rate",
        "/evaluations/omniscience",
    ),
    Evaluation(
        "Humanity's Last Exam",
        "hle",
        "Reasoning & knowledge",
        "/evaluations/humanitys-last-exam",
    ),
    Evaluation(
        "GPQA Diamond",
        "gpqa",
        "Scientific reasoning",
        "/evaluations/gpqa-diamond",
    ),
    Evaluation(
        "SciCode",
        "scicode",
        "Coding",
        "/evaluations/scicode",
    ),
    Evaluation(
        "IFBench",
        "ifbench",
        "Instruction following",
        "/evaluations/ifbench",
    ),
    Evaluation(
        "CritPt",
        "critpt",
        "Physics reasoning",
        "/evaluations/critpt",
    ),
    Evaluation(
        "APEX-Agents-AA",
        "apex_agents",
        "Long-horizon agentic tasks",
        "/evaluations/apex-agents-aa",
    ),
    Evaluation(
        "ITBench-AA",
        "it_bench_sre",
        "Kubernetes incident root-cause analysis",
        "/evaluations/itbench-aa",
    ),
    Evaluation(
        "MMMU-Pro",
        "mmmu_pro",
        "Visual reasoning",
        "/evaluations/mmmu-pro",
    ),
)

CREATOR_COLORS: dict[str, str] = {
    "OpenAI": "#1f1f1f",
    "Meta": "#0089f4",
    "Google": "#34A853",
    "Anthropic": "#cc785c",
    "Mistral": "#fd6f00",
    "DeepSeek": "#2243e6",
    "xAI": "#736cd3",
    "Amazon": "#FF9900",
    "Upstage": "#7c59f5",
    "MiniMax": "#EB3568",
    "NVIDIA": "#86b737",
    "Kimi": "#047AFE",
    "Xiaomi": "#ff6900",
    "MBZUAI Institute of Foundation Models": "#1521a9",
    "Z AI": "#1c7ff8",
    "Alibaba": "#ff7018",
}

DEFAULT_CREATOR_COLOR = "#6b7280"