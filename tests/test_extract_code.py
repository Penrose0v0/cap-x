"""capx.utils.launch_utils._extract_code: prose around bare code is commented out, real errors stay."""

from capx.utils.launch_utils import _extract_code


def test_leading_prose_is_commented_out():
    out = _extract_code("I'll start by querying the environment state.\n\nimport numpy as np\nprint(np.pi)")[0]
    assert out.startswith("# I'll start by querying")
    compile(out, "x", "exec")


def test_comma_after_first_word():
    out = _extract_code("First, I'll query the state to understand the geometry.\n\nh0 = get_handle0_pos()")[0]
    assert out.startswith("# First,")


def test_trailing_prose_and_both_ends():
    out = _extract_code("Here's the plan:\nimport numpy as np\nprint(1)\nThis should lift the cube.")[0]
    assert out.splitlines()[0] == "# Here's the plan:"
    assert out.splitlines()[-1] == "# This should lift the cube."


def test_genuine_syntax_error_is_left_alone():
    code = "import numpy as np\nx = (1,\nprint(x)"
    assert _extract_code(code)[0] == code


def test_valid_code_and_fences_unchanged():
    assert _extract_code("import numpy as np\nprint(3)")[0] == "import numpy as np\nprint(3)"
    assert _extract_code("Sure.\n```python\nprint(2)\n```\nDone.")[0] == "print(2)"


def test_fake_tool_calls_are_not_rescued():
    code = '<invoke name="bash">\n<parameter name="command">echo start</parameter>\n</invoke>'
    assert _extract_code(code)[0] == code


# ---- multi-turn decision parsing and per-variant prompt patching ----
from capx.utils.launch_utils import _parse_multi_turn_decision


def test_decision_regenerate_keyword():
    d, code = _parse_multi_turn_decision("REGENERATE\n```python\nx = 1\n```")
    assert d == "regenerate" and "x = 1" in code


def test_decision_regenerate_mixed_case_at_line_start():
    d, code = _parse_multi_turn_decision("The cube slipped.\n**Regenerate**\n```python\nx = 1\n```")
    assert d == "regenerate" and "x = 1" in code


def test_decision_code_without_keyword_is_regenerate():
    d, code = _parse_multi_turn_decision("The grasp failed, retrying.\n```python\nx = 1\n```")
    assert d == "regenerate" and "x = 1" in code


def test_decision_finish():
    assert _parse_multi_turn_decision("FINISH")[0] == "finish"
    assert _parse_multi_turn_decision("The task looks complete. FINISH")[0] == "finish"
    assert _parse_multi_turn_decision(None)[0] == "finish"


def test_patch_uses_class_prompt_not_the_yamls_inline_one(tmp_path):
    import glob

    import yaml

    from capx.envs.scripts.patch_variant_config import patch
    from capx.envs.simulators.variant_prompts import TASK_PROMPTS

    for task in ("cube_restack", "spill_wipe", "nut_assembly"):
        src = glob.glob(f"env_configs/{task}/*variants_multiturn.yaml")[0]
        dst = tmp_path / f"{task}.yaml"
        patch(src, str(dst), "action_noise_10mm", task, None)
        prompt = yaml.safe_load(open(dst))["env"]["cfg"]["prompt"]
        assert prompt.startswith(TASK_PROMPTS[task].rstrip("\n"))
        assert "After this code executes" in prompt  # the multi-turn hint is kept
    assert "smaller cube" not in yaml.safe_load(open(tmp_path / "cube_restack.yaml"))["env"]["cfg"]["prompt"]
