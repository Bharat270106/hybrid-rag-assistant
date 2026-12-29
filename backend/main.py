"""Serverless-friendly ASGI entrypoint for Vercel Python Functions."""

from app.main import create_app

app = create_app()
