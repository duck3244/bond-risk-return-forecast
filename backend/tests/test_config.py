"""설정 로더 + ECOS 키 해석 테스트."""
import textwrap

from bond_risk.config import ECOS_API_KEY_ENV, EcosConfig, load_config


def test_default_config_has_ecos():
    cfg = load_config()
    assert isinstance(cfg.ecos, EcosConfig)
    assert cfg.ecos.base_url.startswith("https://ecos.bok.or.kr")


def test_env_var_overrides_yaml(tmp_path, monkeypatch):
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(
        textwrap.dedent(
            """
            seed: 1
            ecos:
              api_key: "FROM_YAML"
            """
        ),
        encoding="utf-8",
    )
    # 환경변수가 yaml 값을 덮어써야 함
    monkeypatch.setenv(ECOS_API_KEY_ENV, "FROM_ENV")
    cfg = load_config(yaml_path)
    assert cfg.ecos.api_key == "FROM_ENV"
    assert cfg.ecos.has_key


def test_yaml_key_used_when_no_env(tmp_path, monkeypatch):
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text('ecos:\n  api_key: "FROM_YAML"\n', encoding="utf-8")
    # 개발자 로컬 backend/.env 간섭 차단(.env 가 있으면 키를 주입하므로 테스트 격리)
    monkeypatch.setattr("bond_risk.config._load_dotenv", lambda: None)
    monkeypatch.delenv(ECOS_API_KEY_ENV, raising=False)
    cfg = load_config(yaml_path)
    assert cfg.ecos.api_key == "FROM_YAML"


def test_has_key_false_for_placeholder():
    assert not EcosConfig(api_key="").has_key
    assert not EcosConfig(api_key="YOUR_ECOS_API_KEY").has_key
    assert EcosConfig(api_key="realkey123").has_key
