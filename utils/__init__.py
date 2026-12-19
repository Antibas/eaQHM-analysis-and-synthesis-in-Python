def responseDescription(description: str, status_code: int=200, message: str="", error: str="", items={}, example: dict=None, content_type: str="application/json"):
    return {
        "description": description,
        "content": {
            content_type: {
                "example": {
                    "status_code": status_code,
                    "message": message,
                    "error": error,
                    "items": items
                }
            }
        }
    } if not example else {
        "description": description,
        "content": {
            content_type: {
                "example": example
            }
        }
    }