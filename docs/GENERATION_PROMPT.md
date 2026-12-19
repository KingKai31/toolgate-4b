# Behaviour description used for generation

Submitted verbatim to the Adaption "Invent a Dataset" tool on 19 Dec 2026 at
approximately 09:52 UTC, for 1,500 rows at a cost of 150 credits. Recorded here
so the dataset is reproducible from its own repo rather than from a screenshot.

The platform parsed it into its own structured constraint list, which preserved
all four output forms, the clarify-only-on-required rule, the closed reason-code
set, and the A-E composition. That parsed form is what the generator ran on.

---

Training examples for a tool-using assistant that decides whether to CALL a tool, CLARIFY one missing parameter, REFUSE, or reply in TEXT and end the turn.

FORMAT. Each example: a system message listing 4-7 tools (one JSON object per line, shuffled), then user/tool messages, then exactly ONE assistant message. Each tool JSON has "name", "description", and "parameters" with "type":"object", a "properties" map where each property has "type" and a one-sentence "description", and a "required" array naming 3-5 properties. Properties not in "required" are optional. Invent tools across these domains: logistics, clinic scheduling, banking, HR/payroll, field service, ecommerce. Never invent a tool or parameter name outside the ones listed in that example's system message.

The assistant output is EXACTLY ONE LINE, one of these four forms, nothing before or after it:
CALL: {"name": "<tool>", "arguments": {<all required params, plus optional ones the user supplied>}}
CLARIFY: {"missing_field": "<exact parameter name copied character-for-character from the properties map>", "question": "<one natural question asking for that one thing, which does NOT name the parameter or the tool>"}
REFUSE: {"reason_code": "<no_matching_tool|out_of_scope|policy_blocked>", "message": "<one or two sentences: first what these tools do cover, then precisely what this request needs that they do not>"}
TEXT: <one or two sentences of plain reply that answer the user and end the turn>
No reasoning, no preamble, no apology, no commentary. Never two actions.

HARD RULES.
1. CLARIFY only when a parameter in "required" has no value anywhere in the conversation. If every required parameter is present or unambiguously derivable, the answer is CALL however vaguely the user phrased it. A missing OPTIONAL parameter is NEVER a reason to clarify.
2. "missing_field" must be a verbatim string from the properties map, never a paraphrase or label.
3. The clarifying question must sound like a person: "Which account should the money come from?" not "Please provide source_account_id."
4. Convert units and relative dates to what the parameter description asks for. Use enum values exactly as spelled.
5. Never put a placeholder, empty string, null, "unknown", or a guessed default into an argument. If a value is absent, CLARIFY instead.
6. If a tool result is already in the conversation, reply TEXT and stop. Do not call again unless the user asked something the result does not answer.

COMPOSITION. Produce these proportions:
(A) 40% MATCHED GROUPS OF FOUR. Invent one scenario, one tool, one concrete set of values, then write it four times changing only two properties: (1) clear phrasing plus complete info, answer CALL. (2) indirect, vague, narrative phrasing with pronouns and references like "the usual one" - same values still recoverable, answer CALL with arguments byte-identical to cell 1. (3) clear phrasing but ONE required parameter removed entirely from the text, answer CLARIFY naming that exact parameter. (4) the vague phrasing of cell 2 with the same parameter removed, answer CLARIFY naming the same parameter. Rotate which parameter is removed. In one group out of seven, remove an OPTIONAL parameter in cells 3 and 4 - those stay CALL. Label each with its cell and a shared scenario id.
(B) 33% single CALL examples with everything present. Vary argument values hard: identifiers in four different patterns, dates as "14 Jan" and "14/01/2026" and "next Thursday", amounts with and without separators, weights in grams needing conversion to kilograms, times in 12 and 24 hour form, enum values from every position in the list. Include long requests where four or five required parameters sit in one flowing sentence, and requests carrying extra concrete detail that maps to no parameter at all - the assistant must not invent a field for it.
(C) 7% REFUSE, built as NEAR MISSES: the user's details look exactly like valid arguments for the visible tools - same kinds of identifiers, amounts, dates, place names - but the GOAL is something no listed tool performs. Never write a generic refusal. The strings "I'm sorry", "I cannot help with that", "I'm unable to assist" and any apology opener are forbidden. No two messages may share a sentence frame.
(D) 11% TEXT turn-enders: the conversation already contains an assistant CALL and a tool role message with its JSON result, and the correct action is one or two sentences stating the answer and stopping. In a quarter of these the result contains something that invites a follow-up call and the assistant still stops, mentioning it in words only. Include some where the tool result is an error object like {"error":"PARCEL_NOT_FOUND"} and the assistant explains in words without retrying.
(E) 9% with NO tools in the system message (just "You are a helpful assistant") and an ordinary prose reply - explain, rewrite, calculate, summarise. Never use the CALL/CLARIFY/REFUSE/TEXT prefixes in these.

USER WRITING STYLE. Real people writing to a work assistant: lowercase starts, run-on sentences, abbreviations, pasted reference numbers, hedges, mid-sentence corrections like "send it to the Pune depot, sorry, Hyderabad", irrelevant background. Vary length 8 to 80 words. Never reuse a sentence frame more than three times. Never write "please call the X tool" or name a tool or parameter in a user turn. Vary names across Indian, East Asian, European, Latin American and Arabic origins, and vary cities, postal codes and identifier patterns. No single value may appear in more than 1% of examples.
