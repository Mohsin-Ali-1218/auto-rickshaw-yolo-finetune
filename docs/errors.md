# API Error Codes

All error responses use `Content-Type: application/problem+json` and follow the RFC 9457 Problem Details format described in [docs/API_GUIDELINES.md](API_GUIDELINES.md#5-errors-rfc-9457-problem-details).

## invalid_parameter

- **HTTP status:** 422
- **Title:** Invalid parameter
- **Meaning:** One or more query or path parameters failed validation (for example, `confidence` outside `0`–`1` or `max_detections` outside `1`–`300`).

## invalid_image

- **HTTP status:** 422
- **Title:** Invalid image
- **Meaning:** The uploaded file has a supported media type header but is empty, corrupted, or cannot be decoded as an image.

## unsupported_media_type

- **HTTP status:** 415
- **Title:** Unsupported media type
- **Meaning:** The uploaded image is not in JPEG or PNG format.

## payload_too_large

- **HTTP status:** 413
- **Title:** Payload too large
- **Meaning:** The uploaded image exceeds the 10 MB size limit.

## model_not_found

- **HTTP status:** 404
- **Title:** Model not found
- **Meaning:** No registered model matches the requested `model_id`.

## model_unavailable

- **HTTP status:** 503
- **Title:** Model unavailable
- **Meaning:** The requested model exists in configuration but has not finished loading or is temporarily unavailable for inference.

## not_found

- **HTTP status:** 404
- **Title:** Not found
- **Meaning:** The requested endpoint path does not exist.

## method_not_allowed

- **HTTP status:** 405
- **Title:** Method not allowed
- **Meaning:** The HTTP method used is not supported for this endpoint.

## internal_error

- **HTTP status:** 500
- **Title:** Internal error
- **Meaning:** An unexpected server error occurred while processing the request.

