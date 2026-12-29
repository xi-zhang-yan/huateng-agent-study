from app.prompts.manager import PromptManager


def test_render_with_variables():
    pm = PromptManager({
        "dir": "config/prompts",
        "default_template": "system_default",
        "templates": {
            "system_default": {"file": "system_default.j2", "variables": {"assistant_name": "测试", "company": "Acme"}}
        },
    })
    text = pm.render()
    assert "测试" in text
    assert "Acme" in text


def test_inject_prepends_system_when_none():
    pm = PromptManager({
        "dir": "config/prompts",
        "default_template": "system_default",
        "templates": {"system_default": {"file": "system_default.j2", "variables": {"assistant_name": "X", "company": "Y"}}},
    })
    msgs, name = pm.inject([{"role": "user", "content": "hi"}])
    assert msgs[0]["role"] == "system"
    assert name == "system_default"
    assert msgs[1]["role"] == "user"


def test_inject_merges_existing_system():
    pm = PromptManager({
        "dir": "config/prompts",
        "default_template": "system_default",
        "templates": {"system_default": {"file": "system_default.j2", "variables": {"assistant_name": "X", "company": "Y"}}},
    })
    msgs, _ = pm.inject([{"role": "system", "content": "原有约束"}, {"role": "user", "content": "hi"}])
    assert "原有约束" in msgs[0]["content"]
