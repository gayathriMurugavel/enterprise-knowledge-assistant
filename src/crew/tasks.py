from crewai import Task


def build_tasks(research_agent, response_agent, evaluation_agent):
    research_task = Task(
        description=(
            "Analyze the user question: {question}.\n"
            "Use this retrieved context:\n{context}\n"
            "Use this MCP evidence:\n{mcp_context}\n"
            "Produce a concise evidence brief with key points and source mentions."
        ),
        expected_output="A bullet list of key facts grounded in retrieved context and MCP evidence.",
        agent=research_agent,
    )

    response_task = Task(
        description=(
            "Using the research brief and the same context, produce the final answer to: {question}.\n"
            "Do not invent facts that are not present in the context."
        ),
        expected_output="A final user-facing response with concise supporting references.",
        agent=response_agent,
        context=[research_task],
    )

    evaluation_task = Task(
        description=(
            "Review the final answer for grounding quality.\n"
            "Flag possible hallucinations and suggest one improvement."
        ),
        expected_output="Short quality review with strengths, risks, and one improvement.",
        agent=evaluation_agent,
        context=[response_task],
    )

    return research_task, response_task, evaluation_task
