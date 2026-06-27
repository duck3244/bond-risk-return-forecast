"""설정 로더 — configs/config.yaml + 환경변수(.env) 를 읽어 dataclass 로 노출."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# backend/ 루트 (이 파일 기준 src/bond_risk/config.py → parents[2] == backend/)
BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = BACKEND_ROOT / "configs" / "config.yaml"

# ECOS 인증키를 담는 환경변수 이름 — yaml 의 ecos.api_key 보다 우선한다.
ECOS_API_KEY_ENV = "ECOS_API_KEY"


def _load_dotenv() -> None:
    """backend/.env 가 있으면 환경변수로 로드(python-dotenv 미설치 시 무시)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    env_path = BACKEND_ROOT / ".env"
    if env_path.exists():  # 우리 .env 만 로드(상위 디렉터리 탐색 금지)
        load_dotenv(env_path)


@dataclass
class DataConfig:
    # pykrx OTC 수익률에서 수집하는 국고채 만기(년) — get_otc_treasury_yields 기준
    treasury_maturities: list[float] = field(default_factory=lambda: [1, 3, 5, 10, 20, 30])
    # 신용스프레드 산출용 회사채 등급(국고채 대비)
    corporate_grades: list[str] = field(default_factory=lambda: ["AA-", "BBB-"])
    start: str = "2015-01-01"
    end: str = "2024-12-31"
    # 실데이터 미가용 시 오프라인 합성 패널 사용
    use_synthetic: bool = True
    cache_dir: str = "data/cache"


@dataclass
class RiskConfig:
    rf_annual: float = 0.025          # 무위험(국고채 단기) 연율
    periods_per_year: int = 252       # 일별 영업일
    var_alpha: float = 0.05           # VaR/CVaR 신뢰수준(꼬리 5%)


@dataclass
class EcosConfig:
    """한국은행 ECOS Open API 설정.

    api_key 우선순위: 환경변수 ECOS_API_KEY > configs/config.yaml 의 ecos.api_key.
    키는 ecos.bok.or.kr 회원가입 후 자동 발급되며, .env(권장) 또는 yaml 로 입력한다.
    """

    api_key: str = ""
    base_url: str = "https://ecos.bok.or.kr/api"
    # 시장금리(일별) 통계표코드. 항목코드(국고채 만기별·회사채 등급별·CD·콜)의 권위 매핑은
    # bond_risk.data.ecos (KTB_ITEM_CODES 등)에 있음 — 2026-06 ECOS 조회로 검증.
    market_rate_stat: str = "817Y002"

    @property
    def has_key(self) -> bool:
        return bool(self.api_key and self.api_key != "YOUR_ECOS_API_KEY")


@dataclass
class Config:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    ecos: EcosConfig = field(default_factory=EcosConfig)


def load_config(path: str | Path | None = None) -> Config:
    _load_dotenv()
    path = Path(path) if path else DEFAULT_CONFIG
    raw = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    ecos_raw = raw.get("ecos") or {}
    ecos = EcosConfig(**ecos_raw)
    # 환경변수가 있으면 yaml 값을 덮어쓴다(키를 코드/저장소에 커밋하지 않기 위함).
    env_key = os.getenv(ECOS_API_KEY_ENV)
    if env_key:
        ecos.api_key = env_key

    return Config(
        seed=raw.get("seed", 42),
        data=DataConfig(**(raw.get("data") or {})),
        risk=RiskConfig(**(raw.get("risk") or {})),
        ecos=ecos,
    )
