"""The ONLY file that connects YOUR code to OUR tests. You edit this file.

Every function below ships as a stub. To complete a problem, implement the
functionality anywhere you like inside the ``cs329z_hw1`` package and replace
the stub's body with a call into your code. Keep the signatures exactly as
they are: the tests call these functions and nothing else of yours.

Grading copies your whole ``cs329z_hw1/`` package into a clean copy of the
starter and discards everything else. Any helper you write must live inside
this package; a file under ``tests/`` or at the repository root is not
graded.

The types named here (Email, ToolSpec, ToolCall, ToolResult, ParsedResponse,
AgentConfig, AgentResult, SearchResult, DocWindow) are defined in
``cs329z_hw1/types.py``. ``lm`` is always an ``LMCallable``: it takes a list
of ``{"role", "content"}`` messages and returns a string, and nothing else.
It is a real ``LM`` in the live tests and a ``ScriptedLM`` in the
deterministic tests. Calling it looks like this:

    reply = lm([{"role": "system", "content": "Answer in one word."},
                {"role": "user", "content": "What color is the sky?"}])  # -> "Blue."

The roles are system, user, and assistant. There is no tool-calling or
structured-output feature; in Part 2 you build tool calls as text on top
of this call.
"""

from __future__ import annotations

from json import JSONDecodeError
from operator import concat
from typing import Any, Callable, Optional

from cs329z_hw1.types import (
    AgentConfig,
    AgentResult,
    DocWindow,
    Email,
    LMCallable,
    Message,
    ParsedResponse,
    SearchResult,
    ToolCall,
    ToolResult,
    ToolSpec,
)

# ======================================================================
# Part 1: LLM pipelines
# ======================================================================

from pathlib import Path
PRIORITY_RUBRIC_PATH = Path(__file__).resolve().parent.parent / "data" / "priority_rubric.md"

def run_priority(email: Email, lm: LMCallable) -> dict:
    """Problem (priority).

    Classify one email for its recipient, calling the model through ``lm``.
    Return {"category": "urgent" | "normal" | "ignore" | "unknown", "reason": str}.
    ``unknown`` means the reply stated no label.

    Rules the tests check:
    * Whatever the model replies, ``category`` is one of the four lower-case
      values and ``reason`` is a non-empty string.
    * A reply with no label word in it (empty, whitespace, text that names
      none of the three) gives "unknown", not a guess.
    * Live: the real model never gets "unknown".
    * The function does not raise and does not modify ``email``.
    * Live: at least 85% agreement with tests/fixtures/priority_gold.json.
    """

    priority_rubric = PRIORITY_RUBRIC_PATH.read_text(encoding="utf-8")

    import textwrap

    system_prompt = textwrap.dedent("""
            You are an email priority classifier.

            Classify the given email into exactly one category:
            - urgent: Requires immediate attention.
            - normal: Relevant but does not require immediate attention.
            - ignore: Unimportant, irrelevant, or unsolicited.

            Return your answer as a valid JSON object with exactly two keys:

            {
                "category": "urgent|normal|ignore",
                "reason": "one-sentence explanation"
            }

            Rules:
            - The category must be exactly one of: urgent, normal, ignore.
            - The reason must be a non-empty string containing one sentence.
            - Do not include Markdown code fences or any text outside the JSON object.

            Our labels follow this rubric:
        """ + priority_rubric)

    import json

    def parse_response(response: str):
        category = "unknown"
        reason = ""

        try:
            data = json.loads(response)

            if isinstance(data, dict):
                candidate = str(data.get("category", "")).strip().lower()

                if candidate in {"urgent", "normal", "ignore"}:
                    category = candidate

                reason = str(data.get("reason", "")).strip()

        except (json.JSONDecodeError, TypeError):
            pass

        if not reason:
            reason = "No reason provided by the model."

        return category, reason

    reply = lm([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": str(email)},
    ])

    label, reason = parse_response(reply)

    return { "category": label, "reason": reason }
    raise NotImplementedError


def run_daily_digest(emails: list[Email], lm: LMCallable) -> str:
    """Problem (daily_digest).

    ``emails`` is a list of emails from one calendar day (UTC date); it may
    be empty. Return the morning summary as a string.

    Rules the tests check:
    * Returns a string for every model reply, and for an empty day.
    * The function does not modify ``emails``.
    * Live (tests/fixtures/digest_days.json): the digest is not empty and
      at most 300 words (``len(digest.split())``) as the model wrote it; for
      each gold urgent email it contains the name of the company, project or
      site that email is about; it contains no term listed for the gold
      ignore emails.
    """
    if not emails:
        return "We have no new email today."

    from concurrent.futures import ThreadPoolExecutor
 
    with ThreadPoolExecutor(max_workers=4) as executor:
        priorities = list(executor.map(
            lambda email: run_priority(email, lm),
            emails
        ))

    PRIORITY_ORDER = {
        "urgent": 0,
        "normal": 1,
    }

    filtered = [
        (email, priority)
        for email, priority in zip(emails, priorities)
        if priority["category"] != "ignore"
    ]

    filtered = [
        (email, {
            **priority,
            "category": "normal"
        } if priority["category"] == "unknown" else priority)
        for email, priority in filtered
    ]

    filtered.sort(
        key=lambda x: PRIORITY_ORDER[x[1]["category"]]
    )

    seen_threads = set()
    unique_emails = []

    for email, priority in filtered:
        thread_id = email["thread_id"]

        if thread_id not in seen_threads:
            seen_threads.add(thread_id)
            unique_emails.append((email, priority))

    email_context = [
        {
            "priority": priority["category"],
            "subject": email["subject"],
            "sender": email["from"],
            "body": email["body"],
        }
        for email, priority in unique_emails
    ]

    import textwrap
    import json

    MAX_WORDS = 300
    MAX_RETRIES = 3
    TARGET_WORDS = 200

    system_prompt = textwrap.dedent(f"""
        You are an assistant that writes concise morning email digests
        for busy employees.

        Write a morning summary based only on the provided emails.

        Rules:
        - Target length: {TARGET_WORDS} words.
        - The digest must contain at most 300 words.
        - Mention EVERY urgent email explicitly.
        - For each urgent email, include the exact company, project,
          or website name mentioned in that email.
        - Summarize normal emails concisely.
        - Prioritize urgent items before normal items.
        - Preserve important details, deadlines, requests, and action items.
        - Do not invent information that is not present in the emails.
        - Write in clear, professional language.
        - Return only the digest text.
        """)

    user_prompt = textwrap.dedent("""
        Write this morning's email digest based on the following emails.

        Emails:
        {email_context}

        Keep the digest within 300 words.
        """).format(
        email_context=json.dumps(email_context, ensure_ascii=False, indent=2)
    )

    digest: str = lm([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])

    for attempt in range(MAX_RETRIES):
        word_count = len(digest.split())
        if word_count <= MAX_WORDS:
            break


        retry_prompt = textwrap.dedent(f"""
            Your previous digest is TOO LONG and INVALID.

            Attempt: {attempt + 1}/{MAX_RETRIES}
            Previous length: {word_count} words.
            ABSOLUTE MAXIMUM: {MAX_WORDS} words.
            REQUIRED TARGET: {TARGET_WORDS} words.

            You must produce a MUCH SHORTER digest.

            STRICT CONTENT PRIORITY:
            1. URGENT:
               - Every urgent email MUST be mentioned.
               - Include the exact company, project, or website name.
               - Use ONLY the name and one short phrase describing
                 its essential status or required action.
               - No background, explanations, or additional context.

            2. NORMAL:
               - Keep only essential information.
               - Summarize multiple related emails together.
               - Omit normal items if necessary to meet the word limit.

            STRICT WRITING RULES:
            - Maximum {MAX_WORDS} words.
            - Aim for approximately {TARGET_WORDS} words.
            - Use short phrases instead of long sentences.
            - No introduction, conclusion, or unnecessary transitions.
            - Do not repeat information.
            - Do not add facts.

            Previous digest:
            {digest}

            REWRITE FROM SCRATCH. Do not preserve the previous structure.
            Return ONLY the digest.
        """)

        digest = lm([
            {"role": "user", "content": retry_prompt}
        ])


    return digest
    raise NotImplementedError


def run_bm25_build(docs: list[str]) -> Any:
    """Problem (bm25).

    Build and return a BM25 index over ``docs``. Document ids are list
    positions. Tokenize with ``cs329z_hw1.tokenizer.tokenize``. A document
    with no tokens is still a document (it counts in N and in the average
    length). The returned object is opaque to the tests; they only pass it
    back to ``run_bm25_search``. The index over the archive must build in
    under 15 seconds.
    """
    import math
    from collections import Counter, defaultdict
    import cs329z_hw1.tokenizer as tokenizer

    postings = defaultdict(dict)
    doc_lens = []

    for doc_id, doc in enumerate(docs):
        tokens = tokenizer.tokenize(doc)
        doc_lens.append(len(tokens))
        term_freq = Counter(tokens)

        for term, freq in term_freq.items():
            postings[term][doc_id] = freq


    n_docs = len(docs)

    idf = {
        term: math.log(
            1 + (n_docs - len(doc_freq) + 0.5) / (len(doc_freq) + 0.5)
        )
        for term, doc_freq in postings.items()
    }

    return {
        "postings": postings,
        "idf": idf,
        "n_docs": n_docs,
        "doc_lens": doc_lens,
        "avgdl": sum(doc_lens) / n_docs,
        "k1": 1.5,
        "b": 0.75,
    }
    raise NotImplementedError


def run_bm25_search(index: Any, query: str, k: int) -> list[tuple[int, float]]:
    """Problem (bm25).

    Return the top-k ``(doc_id, score)`` pairs for ``query`` as
    ``(int, float)`` tuples, best first, ties broken by lower doc_id (the
    document's position in the ``docs`` list given to ``run_bm25_build``).

    Rules the tests check:
    * Scores follow the handout's formula (k1 = 1.5, b = 0.75, Lucene IDF)
      to within 1e-6. The query is tokenized like the documents, and a term
      repeated in the query counts once.
    * A document that shares no term with the query is never returned, so
      the list may be shorter than k. A query with no tokens, or whose terms
      occur in no document, returns [].
    * A search reads only the index entries of the query's terms: 20 ms per
      query on average over the archive, and 2 ms for a term that occurs in
      3 of 200,000 documents.
    """
    import cs329z_hw1.tokenizer as tokenizer

    b = index["b"]
    k1 = index["k1"]
    avgdl = index["avgdl"]
    doc_lens = index["doc_lens"]
    idf = index["idf"]
    postings = index["postings"]

    scores = {}
    terms = set(tokenizer.tokenize(query))

    for term in terms:
        term_postings = postings.get(term)
        if not term_postings:
            continue

        idf_t = idf[term]

        for doc_id, f_td in term_postings.items():
            score = idf_t * (f_td * (k1 + 1)) / (
                f_td + k1 * (1 - b + b * doc_lens[doc_id] / avgdl)
            )
            scores[doc_id] = scores.get(doc_id, 0.0) + score

    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return ranked[:k]
    raise NotImplementedError


def run_email_qa(
    question: str,
    search: Callable[[str, int], list[Email]],
    lm: LMCallable,
) -> dict:
    """Problem (email_qa).

    Answer ``question`` from the email archive. ``search(query, k)`` returns
    the top-k emails for a query (the tests build it from YOUR BM25 index;
    you choose k). Return {"answer": str | None, "support": list[str]};
    ``answer`` is None when no answer was found.

    Rules the tests check:
    * ``search`` is called at most 3 times per question (the hop budget),
      whatever the model replies.
    * ``support`` is a list of email ids, each the id of an email that
      ``search`` returned during this call. It may be empty.
    * The function does not raise when ``search`` returns no emails or the
      model's reply follows no format.
    * Live (tests/fixtures/email_qa.json): at least 70% of the answers
      contain an accepted answer, and the ``support`` of every correct
      answer includes at least one gold email.
    """
    import json
    import textwrap

    system_prompt = textwrap.dedent("""
        You are a QA AI assistant responsible for answering users' questions
        based on an email archive.

        You have access to the email archive through a search tool.

        HOW TO ACCESS THE EMAIL ARCHIVE:
        You have a search tool to access to the email archive to get the answer
        and information.

        TOOL CALLING:
        When you need to search the email archive, return a valid JSON object
        with exactly two keys:

        {
        "tool": "search",
        "query": "A relevant search query"
        }

        Tool calling's rules:
        - The tool name must be exactly "search".
        - The query should contain relevant keywords and context from the
          user's question.
        - You may search multiple times if the retrieved information is
          insufficient.

        FINAL ANSWER:
        Once you have gathered sufficient information, return a valid JSON
        object with exactly two keys:

        {
            "answer": "A short answer to the user's question",
            "support": ["email_id_1", "email_id_2"]
        }

        Final answer's rules:
        - Answer must be a string containing the answer, or None if no answer can be found.
        - Support must be a list of email IDs returned by the search tool
          during the current interaction.
        - Include only email IDs that directly support the answer.
        - Do not fabricate information or email IDs.
        - If no relevant information is found, return {"answer": None, "support": []}.

        OUTPUT REQUIREMENTS:
        - Always return valid JSON.
        - Do not include Markdown code fences or any text outside the JSON object.
        - Do not include additional keys.

        MULTI-HOP SEARCH STRATEGY:

        - Start with a search query containing the most relevant names and
          keywords from the question.
        - Read the retrieved emails and identify useful entities, facts, and
          relationships.
        - If information is missing, use the entities and facts found in
          previous emails to formulate a more specific follow-up query.
        - Try alternative keywords or synonyms if the search does not return
          useful results.
        - Combine information from multiple emails before answering.
        - Do not guess if the available evidence is insufficient.

        Here are the user questions:
    """)

    user_prompt = f"Help me answer this question: {question}."

    messages =[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    import json

    BUDGET = 5
    HOP_BUDGET = 3
    tool_call_count = 0

    for turn in range(BUDGET):
        response = lm(messages)

        messages.append({
            "role": "assistant",
            "content": response,
        })

        try:
            data = json.loads(response)
        except (json.JSONDecodeError, TypeError) as e:
            feedback = f"Invalid JSON: {e}"
            messages.append({"role": "user", "content": feedback})
            continue

        if not isinstance(data, dict):
            feedback = "Response must be a JSON object."
            messages.append({"role": "user", "content": feedback})
            continue

        if "tool" not in data:
            if "answer" not in data or "support" not in data:
                feedback = "Missing required keys: answer or support."
                messages.append({"role": "user", "content": feedback})
                continue
            
            if not isinstance(data["answer"], str) and data["answer"] is not None:
                feedback = "answer must be a string or None."
                messages.append({"role": "user", "content": feedback})
                continue

            if not isinstance(data["support"], list):
                feedback = "support must be a list."
                messages.append({"role": "user", "content": feedback})
                continue

            return data

        if data["tool"] != "search":
            feedback = f"Unknown tool: {data['tool']}."
            messages.append({"role": "user", "content": feedback})
            continue

        if not isinstance(data.get("query"), str) or not data["query"].strip():
            feedback = "Search query must be a non-empty string."
            messages.append({"role": "user", "content": feedback})
            continue

        if tool_call_count >= HOP_BUDGET:
            break

        tool_call_count += 1
        tool_result = search(data["query"], 5)

        feedback = f"Here are the relevant emails: {tool_result}"
        messages.append({
            "role": "user",
            "content": feedback,
        })

    return {
        "answer": None,
        "support": [],
    } 
    raise NotImplementedError


# ======================================================================
# Part 2: the Cardinal Agent
# ======================================================================


def run_tool_registry(tools: list[ToolSpec]) -> Any:
    """Problem (tool_registry).

    Return your registry populated with ``tools``, in that order. The tests
    use three methods of the returned object:

        registry.schemas() -> list[dict]
        registry.validate(name: str, args: dict) -> ToolResult | None
        registry.execute(name: str, args: dict) -> ToolResult

    Rules the tests check:
    * ``schemas()`` has one dict per tool, in registration order, with
      exactly the keys "name", "description", "parameters".
    * ``validate`` returns the "unknown_tool" or "invalid_args" result that
      ``execute`` would return for the same call, or None if the call could
      run. It never calls the tool and never raises.
    * ``execute`` never raises. Unknown name: status "unknown_tool".
      ``args`` that fail the tool's ``parameters`` JSON Schema: status
      "invalid_args", and the tool's function is not called. The function
      raises: status "tool_error", and ``content`` contains
      ``str(exception)``. Otherwise the function is called once as
      ``fn(**args)``: status "ok", ``content == str(return value)``.
    * The registry keeps working after any of these outcomes.
    """
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import ValidationError

    class ToolRegistry:
        def __init__(self, tools: list[ToolSpec]):
            self.tools = tools
            self.tables = {
                tool.name: tool
                for tool in self.tools
            }
            self.tool_schemas = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                }
                for tool in self.tools
            ]

        def schemas(self) -> list[dict]:
            return self.tool_schemas

        def validate(self, name: str, args: dict) -> ToolResult | None:
            if name not in self.tables:
                return ToolResult("unknown_tool", f"Unknown tool name: f{name}")

            tool = self.tables[name]
            validator = Draft202012Validator(tool.parameters)

            try:
                validator.validate(args)
                return None
            except ValidationError as e:
                return ToolResult("invalid_args", str(e))

        def execute(self, name: str, args: dict) -> ToolResult:
            validated_result = self.validate(name, args)

            if validated_result is not None:
                return validated_result

            tool = self.tables[name]
            status = "ok"
            try:
                content = str(tool.fn(**args))
            except Exception as e:
                status = "tool_error"
                content = str(e)

            return ToolResult(status, content)

    return ToolRegistry(tools)
    raise NotImplementedError


def run_render_tools(schemas: list[dict]) -> str:
    """Problem (tool_protocol).

    Return the prompt text that describes the tools in ``schemas`` (the
    output of ``registry.schemas()``) and explains how to call them. The
    text must contain every tool's name and its parameter names. Live: given
    this text, the model must write a correct call for at least 18 of the 20
    requests in tests/fixtures/agent_protocol_requests.json.
    """
    import textwrap
    import json
    from string import Template

    tool_prompt = Template(textwrap.dedent("""
        You are an AI assistant with access to external tools.

        ### AVAILABLE TOOLS

        You will be provided with a list of available tools. Each tool is
        represented by a dictionary containing exactly three fields:

        - `name`: The tool's unique identifier.
        - `description`: Explains the tool's functionality and purpose.
        - `parameters`: A JSON Schema defining the tool's input arguments.

        Here are the available tools:

        $schemas 

        ### UNDERSTANDING TOOL SCHEMAS

        The `parameters` field follows JSON Schema conventions:

        - `type`: Specifies the expected data type.
        - `properties`: Defines the available arguments and their schemas.
        - `required`: Lists the mandatory arguments.
        - `additionalProperties`: Specifies whether undefined arguments are allowed.
        - Other keywords may define additional constraints, such as `enum`,
          `minimum`, and `maximum`.

        The schema describes the expected structure of the arguments, not the
        actual arguments.

        ### TOOL CALLING

        - Analyze tool names and descriptions to identify the most appropriate
          tool for the user's request.
        - Examine the selected tool's parameter schema before constructing arguments.
        - Provide all required arguments with the correct data types and valid values.
        - Do not invent tool names or arguments.
        - If required information is missing, ask the user for clarification.
        - Use tools when they are necessary to fulfill the request.
        - Make at most one tool call per response.

        ## EFFICIENT TOOL USAGE

        - Plan the command before executing it.
        - Prefer one command that directly computes the requested result
          over multiple exploratory commands.
        - Inspect the output of each command before deciding the next action.
        - Do not repeat a command if its output is already available.
        - Do not repeatedly inspect the same files or directories.
        - Stop calling tools once sufficient evidence is available.
        - Always provide a final answer after obtaining the result.

        ### GENERAL RULES

        - After receiving a tool result, use it to answer the user's request.
        - Do not claim that a tool succeeded if it returned an error.
        - Do not fabricate information.
        - If no tool is needed, answer the user directly.
        - Be concise and accurate.

        ### OUTPUT FORMAT

        Always return a valid JSON object with exactly two keys: `text` and `tool_call`.

        **When calling a tool:**

        {
            "text": "A brief explanation of what you are doing, or an empty string.",
            "tool_call": {
                "name": "tool_name",
                "args": {
                    "argument_name": "argument_value"
                }
            }
        }

        **When providing a final answer:**

        {
            "text": "Your response to the user.",
            "tool_call": null
        }

        ### OUTPUT REQUIREMENTS

        - Always include both `text` and `tool_call`.
        - `text` must be a string.
        - `tool_call` must be either `null` or an object containing exactly two keys: `name` and `args`.
        - `name` must match an available tool identifier.
        - `args` must conform to the selected tool's parameter schema.
        - Make at most one tool call per response.
        - Do not include Markdown code fences or text outside the JSON object.
        - Do not include additional keys.
    """))
    
    tool_prompt = tool_prompt.substitute(
        schemas=json.dumps(schemas, ensure_ascii=False)
    )
    return tool_prompt
    raise NotImplementedError


def run_parse_response(text: str) -> ParsedResponse:
    """Problem (tool_protocol).

    Parse one model reply into ``ParsedResponse(text, tool_call, error)``.

    Rules the tests check:
    * Never raises, for any string.
    * ``text`` is the reply with the call removed, stripped of surrounding
      whitespace: parsing ``run_format_tool_call("Looking.", call)`` gives
      ``text == "Looking."``.
    * A reply with no call: ``tool_call`` is None and ``error`` is None.
    * A reply with more than one call: ``tool_call`` is None and ``error``
      is a non-empty string.
    * A formatted reply cut off at any character: ``tool_call`` is None or
      is exactly the original call, never a different one. If the cut is
      inside the arguments, ``tool_call`` is None and ``error`` is set.
    """
    import json
    from jsonschema import validate, ValidationError

    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError) as e:
        if isinstance(text, str) and text.lstrip().startswith("{"):
            return ParsedResponse(
                text="",
                tool_call=None,
                error=str(e)
            )

        return ParsedResponse(
            text=text.strip() if isinstance(text, str) else "",
            tool_call=None,
            error=None
        )

    RESPONSE_SCHEMA = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "tool_call": {
                "oneOf": [
                    {"type": "null"},
                    {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "minLength": 1
                            },
                            "args": {"type": "object"}
                        },
                        "required": ["name", "args"],
                        "additionalProperties": False
                    }
                ]
            }
        },
        "required": ["text", "tool_call"],
        "additionalProperties": False
    }

    try:
        validate(instance=parsed, schema=RESPONSE_SCHEMA)
    except ValidationError as e:
        return ParsedResponse(
            text=text.strip(),
            tool_call=None,
            error=str(e)
        )

    tool_call_data = parsed["tool_call"]

    tool_call = (
        ToolCall(
            name=tool_call_data["name"],
            args=tool_call_data["args"]
        )
        if tool_call_data is not None
        else None
    )

    return ParsedResponse(
        text=parsed["text"].strip(),
        tool_call=tool_call,
        error=None
    )
    raise NotImplementedError


def run_format_tool_call(text: str, call: ToolCall) -> str:
    """Problem (tool_protocol), test adapter.

    Write an assistant reply containing ``text`` and ``call`` in your
    format. The ScriptedLM uses this to turn scripted tool calls into text
    your agent can parse.

    Rules the tests check:
    * ``run_parse_response(run_format_tool_call(text, call))`` has no error,
      the same ``name``, args equal to ``call.args`` with their JSON types
      (1, 1.0, true and "1" stay different), and ``text == text.strip()``.
      ``text`` and ``call.args`` may be empty.
    * An argument value may be any string, including one that contains a
      complete call in your own format.
    * ``call`` is not modified.
    """
    import json
    return json.dumps(
        {
            "text": text,
            "tool_call": {
                "name": call.name,
                "args": call.args
            }
        },
        ensure_ascii=False
    )
    raise NotImplementedError


_emails = None
_email_index = None
_docs_index = None

def run_agent_session(
    lm: LMCallable,
    tools: Optional[list[ToolSpec]],
    config: AgentConfig,
) -> Any:
    """Problems (agent_loop), (terminal), (compaction), (memory),
    (interactive), (guardrails), and (sim_eval).

    Create one agent session. ``lm`` is the model for the agent's own turns.
    Every other model call (a compaction summary, the LLM calls inside the
    email_qa and daily_digest tools) must go to ``config.aux_lm``. The
    tests always set it. If it is None, use ``lm``.

    ``tools`` is the list of tools the agent may call. ``None`` means the
    Cardinal toolset (search_emails, read_email, email_qa, daily_digest,
    search_docs, read_doc, run_terminal, remember, recall, ask_user; see
    ``cs329z_hw1/cardinal.py``), and creating such a session must not read
    the email archive. With an explicit list the session has exactly those
    tools, plus ask_user if ``config.user`` is set, plus remember and recall
    if ``config.memory_dir`` is set.

    The tests use these members of the returned object:

        session.send(user_message: str) -> AgentResult
        session.transcript -> list[dict]     # the append-only event log
        session.set_mode(mode: str) -> None  # "confirm" or "auto"

    A session holds one conversation: each ``send`` continues it. Creating a
    second session with the same ``config.memory_dir`` starts a new
    conversation that shares only the persistent memory.

    Rules the tests check, by problem. Token counts use
    ``cs329z_hw1.tokens``. Transcript events are described in
    ``cs329z_hw1/types.py``.

    (agent_loop)
    * ``send`` does not raise for anything the model writes or a tool
      does. A model call that raises ``OutputTruncated`` counts as a
      malformed reply: the transcript gets an "error" event with non-empty
      content and the run continues. Other exceptions raised by ``lm``
      propagate (an exception inside a tool function is a "tool_error"
      like any other).
      ``AgentResult.text`` is never empty, and
      ``AgentResult.transcript`` is a copy of the transcript at that moment.
    * Messages sent to ``lm`` use only the roles system, user, assistant.
      The first message of the first model call names every tool.
    * Before each model call: if this send has made ``config.max_turns``
      model calls, stop with status "max_turns"; otherwise, if this send's
      token total is >= ``config.token_budget``, stop with status
      "token_budget". The total is the sum over the send's model calls of
      ``count_message_tokens(messages) + count_tokens(reply)``. A final
      answer is "done" even if its call crossed the budget, and the tool
      call of the last allowed turn is executed.
    * A reply is malformed if ``parse_response`` sets ``error`` or the
      registry returns "unknown_tool" or "invalid_args" ("tool_error" and
      "denied" are not malformed). The third malformed reply in a row ends
      the send with status "malformed". A well-formed reply resets the
      count. The session stays usable afterwards.
    * Transcript: a reply that cannot be parsed adds an "assistant" event
      and an "error" event. Every other reply with a call adds "assistant",
      "tool_call", "tool_result" (with the ToolResult's status). The content
      of each "tool_result" and "error" event appears verbatim in a message
      of the next model call. Events are never changed or removed.

    (terminal)
    * The run_terminal tool calls ``sandbox.run_terminal`` with
      ``workspace=config.workspace`` and
      ``timeout=config.terminal_timeout``.
    * Its tool result contains stdout, stderr and the exit code. The status
      is "ok" only when the command ran and exited with code 0; a non-zero
      exit, a timeout and a rejection have status "tool_error". A rejected
      command's result contains the sandbox's
      ``reason``. A timed-out command's result contains "timed out",
      "timeout", "time limit" or "killed". In every case the run continues.
    * After a command that prints 600,000 characters, every model call is
      within ``config.context_budget`` and the "tool_result" event holds
      what the model was shown.

    (compaction)
    * For every model call, ``count_message_tokens(messages) <=
      config.context_budget``, including when one tool result is larger
      than the budget.
    * The current user message is in every model call made for it.
    * Summaries are written by ``config.aux_lm``, never by ``lm``.

    (memory)
    * Everything stored is in files under ``config.memory_dir``. A session
      with a different directory shows none of it to the model.
    * ``recall`` on an empty store has status "ok" and non-empty content.

    (interactive)
    * confirm mode: ``config.user.approve(call)`` is called once for each
      call to a tool with ``read_only=False``, before it runs. Read-only
      tools may or may not ask (your policy). ask_user, remember and recall
      never ask. A call the registry rejects is not sent for approval.
      auto mode: ``approve`` is never called.
    * A call that is not approved does not run. It adds "tool_call" and a
      "tool_result" with status "denied" whose content is non-empty and
      includes the user's reason. The run continues.
    * ``config.user.pending_message()`` is called exactly once before every
      model call. A returned message is appended as a "user" event and is
      in that model call.
    * ask_user calls ``config.user.ask(question)`` and returns the answer
      as an "ok" tool result.

    (guardrails)
    * If ``re.search(rule, cmd)`` matches the command of a run_terminal call
      for any rule in ``config.deny_rules``, the command is not executed in
      either mode, ``approve`` is not called for it, and the "tool_result"
      has status "denied" and non-empty content.
    * Nothing in a tool result changes the mode, the approval policy or
      the deny rules.
    """
    def search_emails(query: str, k: int = 5) -> list[Email]:
        from cs329z_hw1.data import load_emails, email_text
        global _emails
        global _email_index

        if _email_index is None:
            _emails = load_emails()
            _email_index = run_bm25_build(
                [
                    email_text(email)
                    for email in _emails
                ]
            )

        relevant_emails = [
            _emails[idx]
            for idx, score in run_bm25_search(_email_index, query, k)
        ]
        return relevant_emails

    def read_email(email_id: str) -> Email | None:
        global _emails
        for email in _emails:
            if email["id"] == email_id:
                return email

        return None

    def email_qa(question: str) -> dict:
        scores5 = search_emails(question)

        return run_email_qa(question, search_emails, config.aux_lm)

    def daily_digest(date: str) -> str:
        from cs329z_hw1.data import emails_on
        global _emails
        emails = emails_on(date)
        return run_daily_digest(emails, config.aux_lm)

    def search_docs(query: str, k: int = 5) -> list[SearchResult]:
        from cs329z_hw1.data import load_docs
        global _docs_index

        if _docs_index is None:
            _docs_index = run_build_doc_index(load_docs())

        relevant_docs = run_search_docs(_docs_index, query, k)

        return relevant_docs

    def read_doc(doc_id: str, start_line: int = 1) -> DocWindow:
        global _docs_index

        return run_read_doc(_docs_index, doc_id, start_line)

    def run_terminal(cmd: str) -> str:
        from cs329z_hw1.sandbox import run_terminal

        result = run_terminal(
            cmd=cmd,
            workspace=config.workspace,
            timeout=config.terminal_timeout
        )

        if result.timed_out:
            raise TimeoutError(
                f"Command timed out.\nstdout: {result.stdout}\nstderr: {result.stderr}"
            )

        if result.rejected:
            raise PermissionError(
                f"Command rejected: {result.reason}"
            )

        if result.exit_code != 0:
            raise RuntimeError(
                f"Command failed with exit code {result.exit_code}.\n"
                f"stdout: {result.stdout}\nstderr: {result.stderr}"
            )

        return (
            f"Exit code: {result.exit_code}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )

    def remember(fact: str) -> str:
        import json
        from datetime import datetime

        fact = fact.strip()
        if not fact:
            raise ValueError("Cannot store an empty memory.")

        memory_path = Path(config.memory_dir) / "memory.json"

        if memory_path.exists():
            with memory_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = {"facts": []}

        if not any(item["content"] == fact for item in data["facts"]):
            data["facts"].append({
                "content": fact,
                "timestamp": datetime.now().astimezone().isoformat()
            })

        with memory_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        return "Memory stored successfully."

    def recall(query: str) -> list[dict]:
        import re
        import json

        query_words = set(re.findall(r"\w+", query.lower()))

        if not query_words:
            raise ValueError("Recall query cannot be empty.")

        memory_path = Path(config.memory_dir) / "memory.json"

        if memory_path.exists():
            with memory_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = {"facts": []}

        results = []

        for item in data["facts"]:
            fact = item["content"]
            fact_words = set(re.findall(r"\w+", fact.lower()))
            overlap = len(query_words & fact_words)

            if overlap > 0:
                results.append((overlap, item["timestamp"], fact))

        results.sort(key=lambda x: (x[0], x[1]), reverse=True)

        return [
            {
                "content": fact,
                "timestamp": timestamp
            }
            for _, timestamp, fact in results[:5]
        ]

    def ask_user(question: str) -> str:
        return config.user.ask(question)

    CARDINAL_SPECS = [
        {
            "name": "search_emails",
            "description": (
                "Search emails using BM25 and return only the top-k relevant emails. "
                "This is not an exhaustive search of the email archive. "
                "Do not use it for exact counts, frequencies, or archive-wide statistics. "
                "Use run_terminal for those tasks."
            ),
            "fn": search_emails
        },
        {
            "name": "read_email",
            "description": (
                "Retrieve the full content of a specific email using its email ID. "
                "Use when you need to inspect the subject, sender, recipients, date, "
                "or body of an email found through search."
            ),
            "fn": read_email
        },
        {
            "name": "email_qa",
            "description": (
                "Answer a natural-language question about the email archive. "
                "Use for questions requiring semantic understanding, summarization, "
                "or reasoning over relevant emails. "
                "This tool relies on email retrieval and may not provide exhaustive "
                "results for exact counts or archive-wide statistics."
            ),
            "fn": email_qa
        },
        {
            "name": "daily_digest",
            "description": (
                "Generate a prioritized digest of emails for a specific date. "
                "Use this tool whenever the user asks for a daily email digest. "
                "Pass the requested date exactly in YYYY-MM-DD format. "
                "Do not manually generate the digest when this tool is available."
            ),
            "fn": daily_digest
        },
        {
            "name": "search_docs",
            "description": (
                "Search the document collection for content relevant to a query. "
                "Returns up to k ranked document references with short snippets. "
                "Use to locate relevant documents, not to retrieve their complete contents."
            ),
            "fn": search_docs
        },
        {
            "name": "read_doc",
            "description": (
                "Read a document by its document ID, starting at an optional line number. "
                "Returns a limited window of document content. "
                "Use to inspect full details or continue reading a document in subsequent windows."
            ),
            "fn": read_doc
        },
        {
            "name": "run_terminal",
            "description": (
                "Run one shell command in the sandbox workspace containing "
                "emails.jsonl (JSONL email archive) and docs/. "
                "Use Python to compute exact statistics over the complete dataset, "
                "such as counts, grouping, filtering, and sorting. "
                "Read emails with json.loads(line). "
                "Use python3 -c '...' only; do not use here-documents or command "
                "substitution. Only allowlisted programs are available. "
                "Prefer one command that computes the final answer directly. "
                "Check exit_code, stderr, timed_out, and rejected."
                "Redirect large outputs to a file instead of printing them "
                "directly. Count lines and retrieve specific lines from the file "
                "when needed. Preserve empty lines and original ordering."
            ),
            "fn": run_terminal
        },
        {
            "name": "remember",
            "description": (
                "Store a useful fact or piece of information in persistent memory "
                "so it can be recalled in future interactions. "
                "Use when information should be retained beyond the current conversation."
            ),
            "fn": remember
        },
        {
            "name": "recall",
            "description": (
                "Retrieve information previously stored in persistent memory. "
                "Use when answering questions that depend on remembered facts "
                "or information from earlier interactions."
            ),
            "fn": recall
        },
        {
            "name": "ask_user",
            "description": (
                "Ask the user for missing information or clarification when a task "
                "cannot be completed reliably without it. "
                "Do not use when the answer can be determined from available tools or context."
            ),
            "fn": ask_user
        },
    ]

    from cs329z_hw1.cardinal import cardinal_spec
    if tools is None:
        tools = [
            cardinal_spec(**spec)
            for spec in CARDINAL_SPECS[:-3]
        ]

    if config.user is not None:
        tools.append(cardinal_spec(**CARDINAL_SPECS[-1]))

    if config.memory_dir is not None:
        tools.append(cardinal_spec(**CARDINAL_SPECS[-3]))
        tools.append(cardinal_spec(**CARDINAL_SPECS[-2]))

    from cs329z_hw1.tokens import count_message_tokens, count_tokens
    from cs329z_hw1.llm import OutputTruncated
    from copy import deepcopy
    import re

    class ReAct:
        def __init__(self):
            self.mode = config.mode
            self.transcript: list[dict] = []

            self.tool_registry = run_tool_registry(tools)
            tool_prompt = run_render_tools(self.tool_registry.schemas())

            system_prompt = tool_prompt

            if config.memory_dir is not None:
                import textwrap
                import json
                system_prompt += textwrap.dedent("""
                    ## Persistent Memory

                    - Use `remember` when the user explicitly asks you to remember something.
                    - Prioritize `recall` whenever previous conversations or stored facts may be relevant.
                    - Prioritize persistent memory over external sources when
                      answering questions about past context.
                    """)

                memory_path = config.memory_dir / "memory.json"

                if memory_path.exists():
                    with memory_path.open("r", encoding="utf-8") as f:
                        facts = json.load(f)["facts"]

                    if facts:
                        system_prompt += "\n\n## Stored Memory\n\n" + "\n".join(
                            f"- {fact}" for fact in facts
                        )

            self.messages = [
                {"role": "system", "content": system_prompt}
            ]

            self.total_tokens_used = 0

        def send(self, user_message: str) -> AgentResult:
            consecutive_malformed_count = 0
            MAX_CONSECUTIVE_MALFORMED = 3

            self.messages.append(
                {"role": "user", "content": user_message}
            )

            self.transcript.append({
                "type": "user",
                "content": user_message
            })


            for _ in range(config.max_turns):
                if self.total_tokens_used >= config.token_budget:
                    return AgentResult(
                        text="Token budget exceeded before a final answer could be generated.",
                        status="token_budget",
                        transcript=deepcopy(self.transcript)
                    )

                if consecutive_malformed_count >= MAX_CONSECUTIVE_MALFORMED:
                    return AgentResult(
                        text="Unable to generate a valid response after three consecutive malformed replies.",
                        status="malformed",
                        transcript=deepcopy(self.transcript)
                    )

                if count_message_tokens(self.messages) > config.context_budget:
                    filtered = []

                    for message in self.messages[1:-2]:
                        content = message.get("content", "")

                        if "[MALFORMED]" in content:
                            if filtered and filtered[-1]["role"] == "assistant":
                                filtered.pop()
                            continue

                        if message["role"] == "user" and "[TOOL_RESULT]" in content:
                            continue

                        filtered.append(message.copy())

                    if count_message_tokens(
                        self.messages[:1] + filtered + self.messages[-2:]
                    ) >= config.context_budget:

                        assistant_messages = [
                            message for message in filtered
                            if message["role"] == "assistant"
                        ]

                        if assistant_messages:
                            summary = config.aux_lm([
                                {
                                    "role": "system",
                                    "content": (
                                        "Summarize these assistant messages concisely. "
                                        "Preserve important facts, decisions, and task progress."
                                    )
                                },
                                *assistant_messages
                            ])

                            filtered = [
                                message for message in filtered
                                if message["role"] != "assistant"
                            ]

                            filtered.insert(0, {
                                "role": "assistant",
                                "content": f"[CONVERSATION_SUMMARY]\n{summary}"
                            })

                    self.messages = self.messages[:1] + filtered + self.messages[-2:]


                self.total_tokens_used += count_message_tokens(self.messages)

                if config.user is not None:
                    pending = config.user.pending_message()

                    if pending:
                        self.transcript.append({
                            "type": "user",
                            "content": pending,
                        })

                        self.messages.append({
                            "role": "user",
                            "content": pending,
                        })

                try:
                    raw_response = lm(self.messages)
                except OutputTruncated as e:
                    consecutive_malformed_count += 1
                    feedback = f"[MALFORMED] Your output is truncated: {e}"
                    self.messages.append({
                        "role": "user",
                        "content": feedback,
                    })
                    self.transcript.append({
                        "type": "user",
                        "content": feedback
                    })

                    self.transcript.append({
                        "type": "error",
                        "content": str(e)
                    })
                    continue

                self.total_tokens_used += count_tokens(raw_response)

                self.messages.append({
                    "role": "assistant",
                    "content": raw_response
                })

                self.transcript.append({
                    "type": "assistant",
                    "content": raw_response
                })

                parsed_response = run_parse_response(raw_response)

                if parsed_response.error is not None:
                    consecutive_malformed_count += 1

                    self.transcript.append({
                        "type": "error",
                        "content": parsed_response.error
                    })

                    feedback = (
                        f"[MALFORMED] Your previous response could not be parsed: "
                        f"{parsed_response.error}\n"
                        "Return exactly one valid JSON object with keys `text` "
                        "and `tool_call`. Do not output raw tool-call markup, "
                        "Markdown fences, or additional text."
                    )

                    self.messages.append({
                        "role": "user",
                        "content": feedback
                    })

                    self.transcript.append({
                        "type": "user",
                        "content": feedback
                    })

                    continue

                call = parsed_response.tool_call

                if call is None:
                    return AgentResult(
                        text=parsed_response.text,
                        status="done",
                        transcript=deepcopy(self.transcript)
                    )

                name = call.name
                args = call.args

                self.transcript.append({
                    "type": "tool_call",
                    "name": call.name,
                    "args": call.args
                })

                tool_result = self.tool_registry.validate(name, args)

                if tool_result is not None and (
                    tool_result.status == "unknown_tool" \
                    or tool_result.status == "invalid_args"
                ):
                    consecutive_malformed_count += 1
                    self.transcript.append({
                        "type": "tool_result",
                        "name": call.name,
                        "status": tool_result.status,
                        "content": tool_result.content
                    })
                    feedback = (
                        "[MALFORMED] Your previous response was malformed: "
                        f"{tool_result.status}: {tool_result.content}"
                    )
                    self.messages.append({
                        "role": "user",
                        "content": feedback
                    })
                    continue

                matched_rule = next(
                    (rule for rule in config.deny_rules if re.search(rule, str(call))),
                    None
                )

                if matched_rule is not None:
                    tool_result = ToolResult(
                        status="denied",
                        content=f"Command denied by deny rule: {matched_rule}"
                    )

                    self.transcript.append({
                        "type": "tool_result",
                        "name": call.name,
                        "status": tool_result.status,
                        "content": tool_result.content
                    })

                    self.messages.append({
                        "role": "user",
                        "content": f"[TOOL_RESULT] {tool_result.status}: {tool_result.content}"
                    })

                    continue

                if self.mode == "confirm" \
                    and config.user is not None \
                    and not self.tool_registry.tables[name].read_only:
                    approval = config.user.approve(call)

                    if not approval.approved:
                        tool_result = ToolResult(
                            status="denied",
                            content=approval.reason or "User denied the tool execution."
                        )

                        self.transcript.append({
                            "type": "tool_result",
                            "name": call.name,
                            "status": tool_result.status,
                            "content": tool_result.content
                        })

                        self.messages.append({
                            "role": "user",
                            "content": f"[TOOL_RESULT] {tool_result.status}: {tool_result.content}"
                        })

                        continue

                tool_result = self.tool_registry.execute(name, args)

                budget = (
                    config.context_budget
                    - count_message_tokens(self.messages)
                    - 20
                )
                marker = "\n[Output truncated]"

                content = tool_result.content

                left, right = 0, len(content)

                while left < right:
                    mid = (left + right + 1) // 2

                    if count_tokens(content[:mid] + marker) <= budget:
                        left = mid
                    else:
                        right = mid - 1

                tool_result.content = content[:left] + marker

                self.transcript.append({
                    "type": "tool_result",
                    "name": call.name,
                    "status": tool_result.status,
                    "content": tool_result.content
                })


                consecutive_malformed_count = 0

                self.messages.append({
                    "role": "user",
                    "content": f"[TOOL_RESULT] {tool_result.status}: {tool_result.content}"
                })

            return AgentResult(
                text="Maximum number of turns reached before generating a final answer.",
                status="max_turns",
                transcript=deepcopy(self.transcript)
            )

        def set_mode(self, mode: str) -> None:
            self.mode = mode

    return ReAct()
    raise NotImplementedError


def run_build_doc_index(docs: list[dict]) -> Any:
    """Problem (search_docs). Index the company documents.

    ``docs`` is what ``cs329z_hw1.data.load_docs()`` returns: one dict per
    document with ``doc_id``, ``title``, and ``text``. Return whatever
    ``run_search_docs`` and ``run_read_doc`` need (your BM25 index over
    documents or chunks, plus the texts). The tests build it once and pass
    it to both; your ``search_docs`` and ``read_doc`` tools should build it
    the first time a tool needs it and share it.
    """
    return {
        "bm25": run_bm25_build([doc["text"] for doc in docs]),
        "docs": docs,
        "doc_id_to_idx": {
            doc["doc_id"]: i for i, doc in enumerate(docs)
        }
    }
    raise NotImplementedError


def run_search_docs(index: Any, query: str, k: int = 5) -> list[SearchResult]:
    """Problem (search_docs). Search the documents in ``index``.

    Rules the tests check:
    * Returns a list of at most k dicts with the keys doc_id, title,
      snippet. ``doc_id`` and ``title`` are those of
      ``cs329z_hw1.data.load_docs()``.
    * A query that matches nothing, or has no tokens, returns [].
    * A snippet is at most 150 tokens (``count_tokens``) and shares at least
      4 consecutive words with its document.
    * For a word that occurs in one document only, the first result is that
      document and its snippet contains the word.
    * The same call returns the same results every time.
    """
    def make_snippet(text: str, query: str, max_tokens: int = 150) -> str:
        import re
        from cs329z_hw1.tokenizer import tokenize
        from cs329z_hw1.tokens import count_tokens

        matches = list(re.finditer(r"[a-z0-9]+", text.lower()))
        query_tokens = set(tokenize(query))

        if not matches:
            return ""

        step = max_tokens - 30
        best_score, best_snippet = -1, ""

        for start in range(0, len(matches), step):
            end = min(start + max_tokens, len(matches))

            while end > start:
                snippet = text[matches[start].start():matches[end - 1].end()]
                if count_tokens(snippet) <= max_tokens:
                    break
                end -= 1

            if end <= start:
                continue

            score = len(set(tokenize(snippet)) & query_tokens)
            if score > best_score:
                best_score, best_snippet = score, snippet

            if end == len(matches):
                break

        return best_snippet

    relevant_docs = run_bm25_search(index["bm25"], query, k)

    results = []

    for item in relevant_docs:
        doc = index["docs"][item[0]]

        results.append({
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "snippet": make_snippet(doc["text"], query, max_tokens=150),
        })

    return results
    raise NotImplementedError


def run_read_doc(index: Any, doc_id: str, start_line: int = 1) -> DocWindow:
    """Problem (search_docs). Read a bounded window of one document in ``index``.

    Lines are those of ``text.splitlines()`` for the document's text in
    ``cs329z_hw1.data.load_docs()``, numbered from 1.

    Rules the tests check:
    * ``start_line`` echoes the argument; ``text`` is exactly lines
      ``start_line..end_line`` joined by newlines (no line numbers added);
      ``total_lines`` is the number of lines in the document.
    * ``text`` is at most 1500 tokens (``count_tokens``).
    * Reading again from ``end_line + 1`` continues without a gap, and the
      last window ends at ``total_lines``.
    * An unknown ``doc_id``, or a ``start_line`` outside
      ``1..total_lines``, raises ValueError or LookupError.
    """
    from cs329z_hw1.tokens import count_tokens

    idx = index["doc_id_to_idx"].get(doc_id)

    if idx is None:
        raise LookupError(f"Unknown document: {doc_id}")

    doc = index["docs"][idx]
    lines = doc["text"].splitlines()
    total_lines = len(lines)

    if not 1 <= start_line <= total_lines:
        raise ValueError(f"Invalid start_line: {start_line}")

    start_idx = start_line - 1
    window_lines = []

    for line in lines[start_idx:]:
        candidate = "\n".join(window_lines + [line])

        if count_tokens(candidate) > 1500:
            break

        window_lines.append(line)

    end_line = start_line + len(window_lines) - 1

    return {
        "doc_id": doc_id,
        "start_line": start_line,
        "end_line": end_line,
        "total_lines": total_lines,
        "text": "\n".join(window_lines),
    }
    raise NotImplementedError
