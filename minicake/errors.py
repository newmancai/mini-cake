"""Diagnostics shared by all capability checks. Unsupported never counts as verified."""
class Finding(ValueError):
    def __init__(self, code, where, detail, status="reject"):
        self.code, self.where, self.detail, self.status = code, where, detail, status
        super().__init__(f"{code} at {where}: {detail}")

    @property
    def path(self):
        return self.where

    def dump(self):
        return vars(self)


def require(ok, code, where, detail, status="reject"):
    if not ok:
        raise Finding(code, where, detail, status)
