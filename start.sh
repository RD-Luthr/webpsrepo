#!/bin/bash
gunicorn linkedin_search_system:app --bind 0.0.0.0:$PORT