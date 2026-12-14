class DocuCiteError(Exception):
    """Base class for all DocuCite errors."""


class ConfigurationError(DocuCiteError):
    """Missing or invalid runtime configuration."""


class ParseError(DocuCiteError):
    """A source document could not be parsed."""


class UnsupportedMimeType(DocuCiteError):
    """No parser is registered for the given MIME type."""


class EmbeddingError(DocuCiteError):
    """The embedding provider failed."""


class LLMError(DocuCiteError):
    """The chat provider failed or returned an unusable response."""


class StorageError(DocuCiteError):
    """A persistence operation failed."""


class NotFound(DocuCiteError):
    """The requested resource does not exist."""
