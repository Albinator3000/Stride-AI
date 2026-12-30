run:
	uvicorn api:app --reload

install:
	pip install -r requirements.txt

migrate:
	alembic upgrade head
