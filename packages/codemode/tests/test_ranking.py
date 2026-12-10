"""Mirror of pi codemode test/ranking.test.ts.

pi's `Intl.Segmenter` gives dictionary words for Chinese, Japanese and Thai;
pidrei's tokenizer gives one token per character of those scripts (unigrams),
so those cases of "segments Unicode words" and the mixed-language case take
unigram expectations. `未知` in "returns nothing for unknown or empty queries"
is `未` and `知` here, which no document contains either.
"""

from types import SimpleNamespace

import pytest

from pidrei_codemode.ranking import SearchDocument, rank_documents, tokenize, tool_search_text


def doc(name: str, text: str, namespace_text: str = "") -> SearchDocument:
    return SearchDocument(name=name, text=text, namespace_text=namespace_text)


class TestTokenize:
    def test_splits_camel_case_and_snake_case_drops_stop_words_and_folds_plurals(self):
        assert tokenize("listIssues for the GitHub_repo") == ["list", "issue", "git", "hub", "repo"]
        assert tokenize("searches queries HTTPServer") == ["search", "query", "http", "server"]
        assert tokenize("repo.issues/search:queries") == ["repo", "issue", "search", "query"]

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("搜索仓库问题", ["搜", "索", "仓", "库", "问", "题"]),
            ("文書を検索", ["文", "書", "を", "検", "索"]),
            ("문서 검색", ["문서", "검색"]),
            ("ค้นหาเอกสาร", ["ค้", "น", "ห", "า", "เ", "อ", "ก", "ส", "า", "ร"]),
            ("Поиск документов", ["поиск", "документов"]),
            ("البحث عن الملفات", ["البحث", "عن", "الملفات"]),
            ("फ़ाइल खोजें", ["फ़ाइल", "खोजें"]),
            ("Éléments cafés", ["éléments", "cafés"]),
        ],
    )
    def test_segments_unicode_words(self, text, expected):
        assert tokenize(text) == expected

    def test_preserves_non_ascii_words_and_splits_mixed_language_identifiers(self):
        # pi keeps `搜索` as one word; here it is one token per character.
        assert tokenize("搜索GitHub_repoIssues résumé cafés") == [
            "搜",
            "索",
            "git",
            "hub",
            "repo",
            "issue",
            "résumé",
            "cafés",
        ]

    def test_normalizes_canonically_equivalent_unicode_text(self):
        assert tokenize("CAFÉ café") == ["café", "café"]

    def test_ignores_whitespace_punctuation_and_emoji(self):
        assert tokenize(" \t，。!? 😀 ") == []


DOCUMENTS = [
    doc("mcp__github__list_issues", "List issues in a repository. state open or closed"),
    doc("mcp__github__create_pull_request", "Open a pull request."),
    doc("mcp__linear__search_issues", "Search Linear issues by text."),
    doc("mcp__docs__search", "Search the documentation."),
]


class TestRankDocuments:
    def test_ranks_by_term_relevance_and_respects_the_limit(self):
        assert rank_documents("issue", DOCUMENTS, 8) == ["mcp__linear__search_issues", "mcp__github__list_issues"]
        assert rank_documents("pull requests", DOCUMENTS, 8)[0] == "mcp__github__create_pull_request"
        assert len(rank_documents("search", DOCUMENTS, 1)) == 1
        assert rank_documents("closed", DOCUMENTS, 8) == ["mcp__github__list_issues"]

    @pytest.mark.parametrize(
        ("text", "query"),
        [
            ("搜索仓库问题", "问题"),
            ("文書を検索", "検索"),
            ("문서 검색", "검색"),
            ("ค้นหาเอกสาร", "เอกสาร"),
            ("Поиск документов", "документов"),
            ("البحث عن الملفات", "الملفات"),
            ("फ़ाइल खोजें", "खोजें"),
            ("Rechercher un café", "café"),
        ],
    )
    def test_matches_unicode_queries(self, text, query):
        assert rank_documents(query, [*DOCUMENTS, doc("localized", text)], 8) == ["localized"]

    def test_returns_nothing_for_unknown_or_empty_queries(self):
        assert rank_documents("kubernetes", DOCUMENTS, 8) == []
        assert rank_documents("the", DOCUMENTS, 8) == []
        assert rank_documents("未知", DOCUMENTS, 8) == []

    def test_searches_the_namespace_text(self):
        namespaced = [doc("mcp__x__run", "Run it.", "mcp__x Kubernetes cluster tools")]
        assert rank_documents("kubernetes", namespaced, 8) == ["mcp__x__run"]

    # https://github.com/earendil-works/pi/issues/11331
    def test_ranks_a_tool_first_when_the_query_is_its_name(self):
        named = [
            doc("mcp__app__queue_read", "Read a queued message of this thread."),
            doc(
                "mcp__dev-app__thread_read",
                "Read durable state and a paginated timeline from any thread. The default view returns user "
                "messages, assistant messages and plans. Continue with afterPosition until hasMore is false.",
            ),
        ]
        for query in ("thread_read", "dev_app__thread_read", "mcp__dev-app__thread_read", "Thread_Read"):
            assert rank_documents(query, named, 1) == ["mcp__dev-app__thread_read"]
        # Partial names still rank by BM25.
        assert rank_documents("read", named, 1) == ["mcp__app__queue_read"]

    # https://github.com/earendil-works/pi/issues/11331
    def test_ranks_a_name_match_above_mentions_in_descriptions(self):
        ci = [
            doc("mcp__ci__status", "Deploy status: last deploy, deploy log, deploy errors."),
            doc(
                "mcp__ci__deploy_release",
                "Start a release of the current branch to an environment, run the migrations, switch traffic over, "
                "and wait until the new version is live and healthy.",
            ),
        ]
        assert rank_documents("deploy", ci, 1) == ["mcp__ci__deploy_release"]

    # https://github.com/earendil-works/pi/issues/11331
    def test_ranks_a_tool_first_when_the_query_contains_its_whole_name(self):
        peekaboo = "mcp__peekaboo Peekaboo controls macOS apps by app name."
        named = [
            doc("mcp__peekaboo__see", "Capture the app window of the peekaboo app and describe the app.", peekaboo),
            doc("mcp__peekaboo__menu", "Click a menu item of an app.", peekaboo),
            doc(
                "mcp__peekaboo__app",
                "Launch, quit, relaunch, focus, hide, or switch applications. Targets an application by name, "
                "bundle identifier, or process ID, and can wait until it is ready.",
                peekaboo,
            ),
            doc("mcp__app__queue_read", "Read a queued message of this thread."),
            doc(
                "mcp__dev-app__thread_read",
                "Read durable state and a paginated timeline from any thread. The default view returns user "
                "messages, assistant messages and plans.",
            ),
        ]
        assert rank_documents("peekaboo app", named, 1) == ["mcp__peekaboo__app"]
        assert rank_documents("open the peekaboo app tool", named, 1) == ["mcp__peekaboo__app"]
        assert rank_documents("read thread_read state", named, 1) == ["mcp__dev-app__thread_read"]
        # Without the whole name, mentions in descriptions decide.
        assert rank_documents("describe window", named, 1) == ["mcp__peekaboo__see"]

    # https://github.com/earendil-works/pi/issues/11331
    def test_ranks_a_tool_matching_more_query_terms_first_whatever_the_scores(self):
        peekaboo = [
            doc("mcp__peekaboo__app", "Launch, quit, focus, or switch applications by name or bundle identifier."),
            doc("mcp__peekaboo__see", "Capture the app window and describe the UI elements of the app."),
            doc("mcp__peekaboo__window", "Move, resize, or close a window of an app."),
            doc("mcp__peekaboo__image", "Take a screenshot of the screen, an app, or a window."),
        ]
        # `window` and `app` are whole names, but each covers one of the two terms.
        assert rank_documents("screenshot window", peekaboo, 1) == ["mcp__peekaboo__image"]
        assert rank_documents("describe app", peekaboo, 1) == ["mcp__peekaboo__see"]
        # An exact name still ranks first.
        assert rank_documents("window", peekaboo, 1) == ["mcp__peekaboo__window"]


# pi #11803
class TestSchemaReferencesInTheSearchText:
    @staticmethod
    def search_text(input_schema: dict) -> str:
        return tool_search_text(SimpleNamespace(description="Inspect records", input_schema=input_schema))

    def test_reads_names_and_descriptions_behind_local_references(self):
        text = self.search_text(
            {
                "type": "object",
                "properties": {"options": {"$ref": "#/$defs/options"}},
                "$defs": {
                    "options": {
                        "type": "object",
                        "properties": {"mode": {"type": "string", "description": "reconciliation"}},
                    }
                },
            }
        )
        assert text == "Inspect records options mode reconciliation"

    def test_follows_escaped_pointer_segments(self):
        text = self.search_text(
            {
                "type": "object",
                "properties": {"range": {"$ref": "#/$defs/date~1range"}},
                "$defs": {"date/range": {"description": "fiscal period"}},
            }
        )
        assert text == "Inspect records range fiscal period"

    def test_reads_recursive_and_shared_definitions_once(self):
        text = self.search_text(
            {
                "type": "object",
                "properties": {
                    "root": {"$ref": "#/$defs/node"},
                    "other": {"$ref": "#/$defs/node"},
                    "self": {"$ref": "#"},
                },
                "$defs": {
                    "node": {
                        "description": "tree node",
                        "properties": {"children": {"type": "array", "items": {"$ref": "#/$defs/node"}}},
                    }
                },
            }
        )
        assert text == "Inspect records root tree node children other self"

    def test_leaves_out_unreferenced_definitions_and_remote_or_missing_references(self):
        text = self.search_text(
            {
                "type": "object",
                "properties": {
                    "remote": {"$ref": "https://example.com/schema.json#/$defs/x"},
                    "missing": {"$ref": "#/$defs/missing"},
                    "malformed": {"$ref": "#/$defs/%E0%A4%A"},
                },
                "$defs": {"unused": {"description": "reconciliation"}},
            }
        )
        assert text == "Inspect records remote missing malformed"
