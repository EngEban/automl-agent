from collections import Counter
from app.main import app


def test_operation_ids_unique():
    ids = []
    for _path, ops in app.openapi()["paths"].items():
        for _method, op in ops.items():
            if isinstance(op, dict) and "operationId" in op:
                ids.append(op["operationId"])
    dup = [i for i, c in Counter(ids).items() if c > 1]
    assert dup == []
