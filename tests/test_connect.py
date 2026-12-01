import pytest

from canon.connect import PROBE_ORDER, chat_models, connect, pick_model, read_paste, shape_of

DEEPSEEK = "sk-" + "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6"


class Reply:
    def __init__(self, status: int, data=None):
        self.status_code = status
        self._data = data

    def json(self):
        if self._data is None:
            raise ValueError("no json")
        return self._data


class FakeGet:
    """Answers by URL prefix; records every URL asked, so tests see where a key went."""

    def __init__(self, answers: dict[str, Reply]):
        self.answers = answers
        self.urls: list[str] = []

    def __call__(self, url, headers=None, timeout=None):
        self.urls.append(url)
        for prefix, reply in self.answers.items():
            if url.startswith(prefix):
                return reply
        return Reply(401, {})


@pytest.mark.parametrize(
    "key, provider",
    [
        ("sk-ant-api03-" + "x" * 40, "anthropic"),
        ("sk-proj-" + "Ab1" * 20, "openai"),
        ("sk-svcacct-" + "Ab1" * 20, "openai"),
        ("sk-" + "A" * 20 + "T3BlbkFJ" + "B" * 20, "openai"),
        (DEEPSEEK, "deepseek"),
        ("AIzaSy" + "A" * 33, "gemini"),
        ("AQ.Ab8RN6" + "x" * 40, "gemini"),
        ("sk-or-v1-" + "f" * 64, "openrouter"),
        ("gsk_" + "a" * 52, "groq"),
        ("xai-" + "a" * 80, "xai"),
        ("nvapi-" + "a" * 60, "nvidia"),
        ("pplx-" + "a" * 48, "perplexity"),
        ("fw_" + "a" * 24, "fireworks"),
        ("tgp_v1_" + "a" * 40, "together"),
        ("csk-" + "a" * 48, "cerebras"),
        ("hf_" + "a" * 34, "huggingface"),
    ],
)
def test_shape_of_recognises_each_provider(key, provider):
    assert shape_of(key) == provider


def test_shape_of_does_not_guess_an_unknown_key():
    assert shape_of("fb0530f7-78c2-4472-aa9f-cd0ce5aaaaff") is None
    assert shape_of("sk-ABCdef") is None  # too short and mixed case: not DeepSeek


def test_read_paste_takes_key_address_and_model_from_a_curl_example():
    pasted = read_paste(
        'curl https://llm.kuku.internal/v1/chat/completions -H "Authorization: Bearer kk_live_0123456789abcdef" '
        "-d '{\"model\": \"kuku-writer-2\", \"messages\": []}'"
    )
    assert pasted.base_url == "https://llm.kuku.internal/v1"
    assert pasted.key == "kk_live_0123456789abcdef"
    assert pasted.model == "kuku-writer-2"
    assert pasted.provider == "gateway"


def test_read_paste_takes_a_python_example():
    pasted = read_paste(
        'client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key="gsk_' + "a" * 52 + '")\n'
        'client.chat.completions.create(model="llama-3.3-70b-versatile", messages=[])'
    )
    assert pasted.provider == "groq"
    assert pasted.base_url is None  # the known address, so Canon uses its own
    assert pasted.key.startswith("gsk_")
    assert pasted.model == "llama-3.3-70b-versatile"


def test_known_shape_sends_the_key_to_that_provider_only():
    get = FakeGet({"https://api.deepseek.com/models": Reply(200, {"data": [{"id": "deepseek-flash"}, {"id": "deepseek-chat"}]})})
    found = connect(DEEPSEEK, get=get)
    assert found.ok
    assert found.route == "deepseek/deepseek-flash"
    assert get.urls == ["https://api.deepseek.com/models"]
    assert found.how == "the key's shape"


def test_unknown_key_tries_the_big_providers_in_order_until_one_accepts():
    get = FakeGet({"https://api.deepseek.com/models": Reply(200, {"data": [{"id": "deepseek-flash"}]})})
    found = connect("weird-key-0123456789abcdefXYZ", get=get)
    assert found.ok and found.provider == "deepseek"
    assert [label for label, _ in found.tried] == ["OpenAI", "DeepSeek"]
    assert found.tried_line == "OpenAI ✗, DeepSeek ✓"
    assert PROBE_ORDER[:2] == ("openai", "deepseek")


def test_unknown_key_without_probing_asks_for_the_address_and_sends_nothing():
    get = FakeGet({})
    found = connect("weird-key-0123456789abcdefXYZ", probe=False, get=get)
    assert not found.ok
    assert "address (URL)" in found.message
    assert get.urls == []


def test_no_provider_accepts_means_a_private_gateway():
    found = connect("weird-key-0123456789abcdefXYZ", get=FakeGet({}))
    assert not found.ok
    assert "gateway" in found.message
    assert len(found.tried) == len(PROBE_ORDER)


def test_gateway_without_a_model_list_still_connects_when_the_model_is_pasted():
    get = FakeGet({"https://gw.example.com": Reply(404, {})})
    found = connect('https://gw.example.com/v1 key=kk_live_0123456789abcdef model="house-model"', get=get)
    assert found.ok
    assert found.route == "openai/house-model"
    assert found.base_url == "https://gw.example.com/v1"


def test_gateway_without_v1_is_retried_with_v1():
    get = FakeGet(
        {
            "https://gw.example.com/llm/v1/models": Reply(200, {"data": [{"id": "text-embedding-x"}, {"id": "house-chat"}]}),
            "https://gw.example.com/llm/models": Reply(404, {}),
        }
    )
    found = connect("https://gw.example.com/llm kk_live_0123456789abcdef", get=get)
    assert found.ok
    assert found.base_url == "https://gw.example.com/llm/v1"
    assert found.model == "house-chat"


def test_gemini_list_drops_the_models_prefix_and_non_chat_models():
    get = FakeGet(
        {
            "https://generativelanguage.googleapis.com": Reply(
                200,
                {
                    "models": [
                        {"name": "models/text-embedding-004", "supportedGenerationMethods": ["embedContent"]},
                        {"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                    ]
                },
            )
        }
    )
    found = connect("AIzaSy" + "A" * 33, get=get)
    assert found.route == "gemini/gemini-3.5-flash-lite"
    assert found.models == ["gemini-3.5-flash-lite"]


def test_pick_model_prefers_the_provider_list_and_skips_non_chat():
    names = ["text-embedding-3-large", "whisper-1", "gpt-4o-mini", "gpt-4o"]
    assert chat_models(names) == ["gpt-4o-mini", "gpt-4o"]
    assert pick_model("openai", names) == "gpt-4o-mini"
    assert pick_model("anthropic", ["claude-opus-x", "claude-sonnet-x", "claude-haiku-x"]) == "claude-sonnet-x"


def test_rejected_known_key_says_which_provider_refused():
    found = connect(DEEPSEEK, get=FakeGet({}))
    assert not found.ok
    assert "DeepSeek did not accept" in found.message


@pytest.mark.parametrize("status", [429, 500, 503, 404])
def test_a_busy_or_missing_model_list_still_connects_a_known_key(monkeypatch, status):
    import canon.connect as connect_module

    monkeypatch.setattr(connect_module, "RETRY_PAUSE", 0)
    get = FakeGet({"https://api.deepseek.com/models": Reply(status, {})})
    found = connect(DEEPSEEK, get=get)
    assert found.ok
    assert found.route == "deepseek/deepseek-flash"  # the usual model; the test call decides


def test_a_flaky_model_list_is_retried_once(monkeypatch):
    import canon.connect as connect_module

    monkeypatch.setattr(connect_module, "RETRY_PAUSE", 0)
    replies = iter([Reply(503, {}), Reply(200, {"data": [{"id": "deepseek-chat"}]})])
    found = connect(DEEPSEEK, get=lambda url, headers=None, timeout=None: next(replies))
    assert found.ok and found.model == "deepseek-chat"


def test_a_rejected_key_is_never_papered_over(monkeypatch):
    import canon.connect as connect_module

    monkeypatch.setattr(connect_module, "RETRY_PAUSE", 0)
    found = connect(DEEPSEEK, get=FakeGet({"https://api.deepseek.com/models": Reply(401, {})}))
    assert not found.ok
    assert found.message == "DeepSeek did not accept this key."


@pytest.mark.parametrize("pasted", ["  {k}  \n", '"{k}"', "Bearer {k}", "DEEPSEEK_API_KEY={k}", 'api_key = "{k}"'])
def test_the_key_is_found_however_it_was_pasted(pasted):
    assert read_paste(pasted.format(k=DEEPSEEK)).key == DEEPSEEK


def test_a_company_server_without_a_model_list_asks_for_the_model_name():
    get = FakeGet({"https://ai.company.example/v1/models": Reply(404, {})})
    found = connect("kk_live_0123456789abcdef\nhttps://ai.company.example/v1", get=get)
    assert not found.ok
    assert "Model name box" in found.message


def test_a_company_server_with_the_model_name_typed_connects():
    get = FakeGet({"https://ai.company.example/v1/models": Reply(404, {})})
    found = connect('kk_live_0123456789abcdef\nhttps://ai.company.example/v1\nmodel="house-model"', get=get)
    assert found.ok and found.route == "openai/house-model"


def test_a_company_server_that_rejects_the_key_says_so_plainly():
    get = FakeGet({"https://ai.company.example/v1/models": Reply(401, {})})
    found = connect("kk_live_0123456789abcdef\nhttps://ai.company.example/v1", get=get)
    assert found.message == "That server rejected the key. Check the key was copied whole."
