from db.database import engine
from db.database import Base

import db.models


def init_db():
    Base.metadata.create_all(
        bind=engine
    )

    print(
        "PostgreSQL 表创建完成"
    )


if __name__ == "__main__":
    init_db()