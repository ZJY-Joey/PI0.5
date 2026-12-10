def aligned_offset(request_index: int, current_index: int, horizon: int) -> int:
    """Index of the new action scheduled for the current control tick."""
    offset = current_index - request_index
    if not 0 <= offset < horizon:
        raise ValueError("Policy response is outside the action horizon")
    return offset
