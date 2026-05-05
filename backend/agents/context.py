"""Context variables for passing request-scoped data to LangChain tools.

Tools like get_patient_context need access to the DB session, user ID,
and file data, but LangChain @tool functions only accept string arguments.
We use contextvars to pass this data from the coordinator to tools.
"""

from contextvars import ContextVar

request_context: ContextVar[dict] = ContextVar("request_context")
