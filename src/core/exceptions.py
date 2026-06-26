class TalentIQException(Exception):
    """Base exception class for TalentIQ project."""
    pass

class ParserError(TalentIQException):
    """Raised when document parsing fails."""
    pass

class DataLoaderError(TalentIQException):
    """Raised when data loading fails."""
    pass

class ValidationError(TalentIQException):
    """Raised when schema validation fails."""
    pass

class EmbeddingError(TalentIQException):
    """Raised when embedding generation fails."""
    pass
