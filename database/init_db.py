
from sqlalchemy import text

from database.connection import Base, engine

# Import models so SQLAlchemy registers the tables
from database.models import Conversation, Message
from database.chat_repository import ensure_summary_cursor_column


def initialize_database():

    # Create tables if they don't already exist
    Base.metadata.create_all(bind=engine)
    ensure_summary_cursor_column()

    # Verify database connectivity
    with engine.connect() as connection:
        result = connection.execute(text("SELECT 1"))
        print("Database test:", result.scalar())

    print("EcoLearn database initialized successfully!")


if __name__ == "__main__":
    initialize_database()
