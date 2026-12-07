"""Application error types.

Every error carries a ``user_message`` that is safe to show in the UI.
Technical detail goes to the server log, never to the browser.
"""


class AppError(Exception):
    user_message = "Something went wrong. Please try again."

    def __init__(self, message: str | None = None, *, user_message: str | None = None):
        super().__init__(message or user_message or self.user_message)
        if user_message:
            self.user_message = user_message


class ConfigurationError(AppError):
    user_message = "The application is not configured correctly. Check the environment settings."


class DatabaseUnavailableError(AppError):
    user_message = "The knowledge base is temporarily unavailable. Please try again shortly."


class AuthenticationError(AppError):
    user_message = "Authentication is required. Sign in and try again."


class RateLimitError(AppError):
    user_message = "Too many requests. Please wait a moment and try again."

    def __init__(self, message: str | None = None, *, user_message: str | None = None, retry_after: int = 1):
        super().__init__(message, user_message=user_message)
        self.retry_after = max(1, int(retry_after))


class NotFoundError(AppError):
    user_message = "That item could not be found."


class UploadError(AppError):
    user_message = "This file could not be uploaded."


class InvalidFilenameError(UploadError):
    user_message = "This file name is not allowed. Rename the file and try again."


class UnsupportedFileError(UploadError):
    user_message = "This file type is not supported. Upload a PDF, TXT or Markdown file."


class FileTooLargeError(UploadError):
    user_message = "This file is larger than the upload limit."


class ExtractionError(AppError):
    user_message = "The text in this document could not be read."


class EmbeddingError(AppError):
    user_message = "The document could not be embedded. Check the embedding service settings."


class RetrievalError(AppError):
    user_message = "I couldn't retrieve relevant sources. Please try again."


class LLMError(AppError):
    user_message = "The response could not be generated. Please try again."
