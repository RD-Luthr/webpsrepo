#!/usr/bin/env python3
"""
LinkedIn Candidate Search System
Converts n8n workflow to Python script with full functionality
"""

import asyncio
import json
import time
import re
import requests
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
import pandas as pd
from supabase import create_client, Client
import openai
import google.generativeai as genai
from urllib.parse import urlencode
import logging
from pathlib import Path
import PyPDF2
import io
import os
import asyncio

from dotenv import load_dotenv

import os
from dotenv import load_dotenv

# Get the directory where this script is located
current_dir = os.path.dirname(os.path.abspath(__file__))

# Construct the path to the .env file
env_path = os.path.join(current_dir, ".env")

# Load environment variables from the .env file
print(f"🔍 Loading .env from: {env_path}")
load_dotenv(dotenv_path=env_path)

# Optional: verify load
print("✅ SUPABASE_URL:", os.getenv("SUPABASE_URL"))

# 🔒 Force loading from full absolute path
env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.env"))
print(f"🔍 Loading .env from: {env_path}")
load_dotenv(dotenv_path=env_path)

# Debug print
print("✅ SUPABASE_URL:", os.getenv("SUPABASE_URL"))
# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from dataclasses import dataclass

@dataclass
class Config:
    """Configuration class for API keys and settings"""
    OPENAI_API_KEY: str = None
    GEMINI_API_KEY: str = None
    GOOGLE_CUSTOM_SEARCH_API_KEY: str = None
    GOOGLE_CUSTOM_SEARCH_CX: str = None
    APIFY_API_TOKEN: str = None
    SUPABASE_URL: str = None
    SUPABASE_KEY: str = None
    MAX_SEARCH_PAGES: int = 10
    MAX_CANDIDATES: int = 110
    APIFY_WAIT_TIME: int = 30

    def __post_init__(self):
        self.OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
        self.GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
        self.GOOGLE_CUSTOM_SEARCH_API_KEY = os.getenv("GOOGLE_CUSTOM_SEARCH_API_KEY")
        self.GOOGLE_CUSTOM_SEARCH_CX = os.getenv("GOOGLE_CUSTOM_SEARCH_CX")
        self.APIFY_API_TOKEN = os.getenv("APIFY_API_TOKEN")
        self.SUPABASE_URL = os.getenv("SUPABASE_URL")
        self.SUPABASE_KEY = os.getenv("SUPABASE_KEY")

@dataclass
class SearchRequest:
    """Structure for search request data"""
    client: str
    title: str
    seniority: str
    location: str
    must_have: str
    nice_to_have: str
    notes: str

@dataclass
class Candidate:
    """Structure for candidate data"""
    name: str
    linkedin_url: str
    headline: str
    location: str
    skills: str
    job1: str
    job2: str = ""
    job3: str = ""
    summary: str = ""
    score: float = 0.0
    reason: str = ""

class LinkedInSearchSystem:
    def __init__(self, config: Config):
        self.config = config
        self.supabase: Client = create_client(config.SUPABASE_URL, config.SUPABASE_KEY)
        
        # Initialize API clients
        openai.api_key = config.OPENAI_API_KEY
        genai.configure(api_key=config.GEMINI_API_KEY)
        
        self.gemini_model = genai.GenerativeModel('gemini-2.0-flash-exp')
        
    async def generate_boolean_query(self, search_request: SearchRequest) -> str:
        """Generate optimized boolean search query using AI"""
        prompt = f"""Convert the role search string 
`{search_request.title} {search_request.seniority} {search_request.location} {search_request.must_have} {search_request.nice_to_have} {search_request.notes} site:linkedin.com/in` 
into a cleaned-up Google Custom Search boolean query that effectively targets executive-level profiles on LinkedIn while preserving the original intent. Please output only the final boolean query."""
        
        system_message = """You are an expert Boolean query builder for Google Custom Search. Your job is to take informal search strings (like text messages) and convert them into precise boolean queries optimized for executive talent discovery on LinkedIn.

Always return the cleaned query in plain text. Use operators like OR, quoted phrases, and site: filters. Output only the query."""
        
        try:
            response = await self._call_gemini(prompt, system_message)
            return response.strip()
        except Exception as e:
            logger.error(f"Error generating boolean query: {e}")
            # Fallback to basic query
            return f'"{search_request.title}" "{search_request.seniority}" site:linkedin.com/in'
    
    async def _call_gemini(self, prompt: str, system_message: str = "") -> str:
        """Call Gemini AI model"""
        full_prompt = f"{system_message}\n\n{prompt}" if system_message else prompt
        response = self.gemini_model.generate_content(full_prompt)
        return response.text
    
    async def _call_openai(self, prompt: str, system_message: str = "", response_format: str = "text") -> str:
        """Call OpenAI model"""
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})

        kwargs = {
            "model": "gpt-4o",
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 200 if response_format == "json" else 1000
        }

        if response_format == "json":
            kwargs["response_format"] = {"type": "json_object"}

        response = openai.chat.completions.create(**kwargs)
        return response.choices[0].message.content
    
    def simplify_boolean_query(self, query: str) -> str:
        """Simplify boolean query for broader results"""
        prompt = f"""Simplify the following Google Custom Search boolean query to be broader and more inclusive, while still targeting executive-level LinkedIn profiles.

Return only the cleaned query in plain text:
{query}"""
        
        system_message = """You are an expert Boolean query builder for Google Custom Search. Your job is to take informal search strings (like text messages) and convert them into precise boolean queries optimized for executive talent discovery on LinkedIn.

Always return the cleaned query in plain text. Use operators like OR, quoted phrases, and site: filters. Output only the query."""
        
        try:
            response = self.gemini_model.generate_content(f"{system_message}\n\n{prompt}")
            return response.text.strip()
        except Exception as e:
            logger.error(f"Error simplifying query: {e}")
            return query
    
    async def search_google_custom(self, query: str, start_index: int = 1) -> Dict[str, Any]:
        """Perform Google Custom Search"""
        params = {
            'key': self.config.GOOGLE_CUSTOM_SEARCH_API_KEY,
            'cx': self.config.GOOGLE_CUSTOM_SEARCH_CX,
            'q': query,
            'start': start_index
        }
        
        url = f"https://customsearch.googleapis.com/customsearch/v1?{urlencode(params)}"
        
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Google search error: {e}")
            return {"items": [], "searchInformation": {"totalResults": "0"}}
    
    async def search_with_fallback(self, initial_query: str) -> List[Dict[str, Any]]:
        """Search with progressive fallback queries"""
        all_results = []
        current_query = initial_query
        
        for attempt in range(3):  # Try up to 3 progressively simpler queries
            logger.info(f"Search attempt {attempt + 1} with query: {current_query}")
            
            current_start = 1
            page_count = 0
            
            while page_count < self.config.MAX_SEARCH_PAGES:
                search_result = await self.search_google_custom(current_query, current_start)
                
                if not search_result.get("items"):
                    logger.info(f"No results for query: {current_query}")
                    break
                
                items = search_result.get("items", [])
                total_results = int(search_result.get("searchInformation", {}).get("totalResults", 0))
                
                # Extract LinkedIn URLs
                for item in items:
                    link = item.get("link", "")
                    if "linkedin.com/in/" in link:
                        all_results.append({
                            "link": link,
                            "title": item.get("title", ""),
                            "snippet": item.get("snippet", "")
                        })
                
                # Check pagination
                next_page = search_result.get("queries", {}).get("nextPage")
                if not next_page or current_start > 41:
                    break
                
                current_start = next_page[0].get("startIndex", current_start + 10)
                page_count += 1
                
                # Rate limiting
                await asyncio.sleep(1)
            
            # If we have enough results, stop
            if len(all_results) >= 30:
                break
                
            # Simplify query for next attempt
            current_query = self.simplify_boolean_query(current_query)
            
        return all_results
    
    async def scrape_linkedin_profiles(self, linkedin_urls: List[str]) -> List[Dict[str, Any]]:
        print("⚠️  [MOCK] Skipping actual Apify scrape...")
        
        # Simulate a few raw LinkedIn profile structures
        return [
            {
                "profileUrl": "https://www.linkedin.com/in/johnsmith",
                "basic_info": {
                    "fullname": "John Smith",
                    "headline": "VP of Marketing at Nike",
                    "location": {
                        "full": "New York, NY"
                    },
                    "about": "Experienced marketing leader with DTC and branding expertise."
                },
                "experience": [
                    {
                        "title": "VP of Marketing",
                        "company": "Nike",
                        "location": "New York, NY",
                        "start_date": {"year": 2021},
                        "end_date": None,
                        "description": "Led global brand campaigns for direct-to-consumer channels.",
                        "skills": ["Branding", "DTC", "Leadership"]
                    },
                    {
                        "title": "Marketing Director",
                        "company": "Adidas",
                        "location": "Portland, OR",
                        "start_date": {"year": 2018},
                        "end_date": {"year": 2021},
                        "description": "Managed cross-functional retail marketing teams.",
                        "skills": ["Retail", "Team Management"]
                    }
                ],
                "education": [
                    {
                        "degree": "MBA",
                        "field_of_study": "Marketing",
                        "school": "Wharton School"
                    }
                ]
            }
        ]
    
    # async def scrape_linkedin_profiles(self, linkedin_urls: List[str]) -> List[Dict[str, Any]]:
    #     """Scrape LinkedIn profiles using Apify"""
    #     if not linkedin_urls:
    #         return []
        
    #     # Use the "poor" scraper as it's more reliable
    #     actor_id = "apimaestro~linkedin-profile-batch-scraper-no-cookies-required"
        
    #     # Extract usernames from URLs
    #     usernames = []
    #     for url in linkedin_urls[:self.config.MAX_CANDIDATES]:
    #         if "/in/" in url:
    #             username = url.split("/in/")[-1].split("/")[0].split("?")[0]
    #             usernames.append(username)
        
    #     if not usernames:
    #         return []
        
    #     # Start Apify run
    #     run_data = {"usernames": usernames}
        
    #     try:
    #         # Start the run
    #         response = requests.post(
    #             f"https://api.apify.com/v2/acts/{actor_id}/runs",
    #             params={"token": self.config.APIFY_API_TOKEN},
    #             json=run_data,
    #             timeout=30
    #         )
    #         response.raise_for_status()
    #         run_info = response.json()
    #         run_id = run_info["data"]["id"]
            
    #         logger.info(f"Started Apify run: {run_id}")
            
    #         # Wait for completion
    #         while True:
    #             await asyncio.sleep(self.config.APIFY_WAIT_TIME)
                
    #             status_response = requests.get(
    #                 f"https://api.apify.com/v2/actor-runs/{run_id}",
    #                 params={"token": self.config.APIFY_API_TOKEN},
    #                 timeout=30
    #             )
    #             status_response.raise_for_status()
    #             status_data = status_response.json()
                
    #             status = status_data["data"]["status"]
    #             logger.info(f"Apify run status: {status}")
                
    #             if status == "SUCCEEDED":
    #                 break
    #             elif status in ["FAILED", "ABORTED", "TIMED-OUT"]:
    #                 logger.error(f"Apify run failed with status: {status}")
    #                 return []
            
    #         # Get results
    #         dataset_id = status_data["data"]["defaultDatasetId"]
    #         results_response = requests.get(
    #             f"https://api.apify.com/v2/datasets/{dataset_id}/items",
    #             params={"token": self.config.APIFY_API_TOKEN},
    #             timeout=60
    #         )
    #         results_response.raise_for_status()
            
    #         return results_response.json()
            
    #     except Exception as e:
    #         logger.error(f"Error scraping profiles: {e}")
    #         return []
    
    
    
    def extract_profile_data(self, raw_profiles: List[Dict[str, Any]]) -> List[Candidate]:
        """Extract and structure profile data"""
        candidates = []
        
        for profile in raw_profiles:
            try:
                basic = profile.get("basic_info", {})
                location = basic.get("location", {})
                experience = profile.get("experience", [])
                
                # Extract skills
                all_skills = []
                for job in experience:
                    if job.get("skills") and isinstance(job["skills"], list):
                        all_skills.extend(job["skills"])
                unique_skills = list(set(all_skills))
                skills = ", ".join(unique_skills)
                
                # Extract education
                education = profile.get("education", [])
                edu_str = ""
                if education:
                    edu = education[0]
                    degree = edu.get("degree", "")
                    field = edu.get("field_of_study", "")
                    school = edu.get("school", "")
                    if degree and field and school:
                        edu_str = f"{degree}, {field} at {school}"
                    elif degree and school:
                        edu_str = f"{degree} at {school}"
                    elif school:
                        edu_str = school
                
                # Extract job experiences
                jobs = experience[:3]
                job_descriptions = {}
                for i, job in enumerate(jobs, 1):
                    title = job.get("title", "")
                    company = job.get("company", "") or job.get("company_name", "")
                    job_location = job.get("location", "")
                    start_year = job.get("start_date", {}).get("year", "") if job.get("start_date") else ""
                    end_year = job.get("end_date", {}).get("year", "Present") if job.get("end_date") else "Present"
                    description = (job.get("description", "") or "")[:400].replace("\n", " ")
                    
                    job_descriptions[f"job{i}"] = f"{title} at {company}{', ' + job_location if job_location else ''} ({start_year}–{end_year}): {description}".strip()
                
                candidate = Candidate(
                    name=basic.get("fullname", "") or f"{basic.get('first_name', '')} {basic.get('last_name', '')}".strip(),
                    linkedin_url=profile.get("profileUrl", ""),
                    headline=basic.get("headline", ""),
                    location=location.get("full", "") or location.get("city", ""),
                    skills=skills,
                    job1=job_descriptions.get("job1", ""),
                    job2=job_descriptions.get("job2", ""),
                    job3=job_descriptions.get("job3", ""),
                    summary=(basic.get("about", "") or "")[:1000]
                )
                
                candidates.append(candidate)
                
            except Exception as e:
                logger.error(f"Error extracting profile data: {e}")
                continue
        
        return candidates
    
    def filter_recent_employment(self, candidates: List[Candidate]) -> List[Candidate]:
        """Filter candidates with recent employment (within 1 year)"""
        filtered = []
        cutoff_date = datetime(2024, 8, 5)  # Aug 5, 2024
        
        for candidate in candidates:
            job1 = candidate.job1
            if not job1:
                continue
            
            # Extract date from job string
            match = re.search(r'\(\s*([A-Za-z]{3,9})?\s*?(\d{4})\s*[–-]\s*Present', job1, re.IGNORECASE)
            
            if not match:
                continue
            
            month_str, year_str = match.groups()
            try:
                year = int(year_str)
                
                # Convert month to number
                month_map = {
                    'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
                    'jul': 7, 'aug': 8, 'sep': 9, 'sept': 9, 'oct': 10, 'nov': 11, 'dec': 12
                }
                
                month = 1  # default to January
                if month_str:
                    month = month_map.get(month_str.lower(), 1)
                
                start_date = datetime(year, month, 1)
                
                if start_date <= cutoff_date:
                    filtered.append(candidate)
                    
            except (ValueError, KeyError):
                continue
        
        return filtered
    
    async def score_candidates(self, candidates: List[Candidate], search_query: str) -> List[Candidate]:
        """Score candidates against search criteria"""
        scored_candidates = []
        
        system_message = """You are a specialized executive search analyst reviewing structured candidate data. Your task is to identify and return only the top 3 candidates that best match the search criteria, based on fields like name, headline, job history, skills, and summary.

You should:
- Interpret and score candidates according to relevance to the search Boolean.
- Prefer senior-level candidates with matching titles and multi-site or M&A experience.
- Exclude junior or unrelated industry profiles.
- Consider location and domain fit.
- Output must be in clean JSON only — no commentary or extra explanation.

Return only a flat JSON array with fields:
- name
- linkedin_url
- reason (1–2 sentence justification)

If no candidates match, return an empty array."""
        
        # Process in batches
        batch_size = 10
        for i in range(0, len(candidates), batch_size):
            batch = candidates[i:i + batch_size]
            
            for candidate in batch:
                prompt = f"""You are an executive search assistant.

Evaluate the following candidate against this Boolean search string. Score the candidate from 0 to 10 based on how well their experience matches the search criteria. Keep your reasoning short and objective.

Search Criteria:
{search_query}

Candidate:
Name: {candidate.name}
Headline: {candidate.headline}
Skills: {candidate.skills}
Job1: {candidate.job1}
Job2: {candidate.job2}
Job3: {candidate.job3}

Output a JSON like:
{{
  "name": "{candidate.name}",
  "score": <integer between 0 and 10>,
  "reason": "<1 sentence>"
}}"""
                
                try:
                    response = await self._call_openai(prompt, system_message, "json")
                    score_data = json.loads(response)
                    
                    candidate.score = int(score_data.get("score", 0))
                    candidate.reason = score_data.get("reason", "")
                    scored_candidates.append(candidate)
                    
                except Exception as e:
                    logger.error(f"Error scoring candidate {candidate.name}: {e}")
                    candidate.score = 0
                    candidate.reason = "Error in scoring"
                    scored_candidates.append(candidate)
        
        # Sort by score (descending)
        scored_candidates.sort(key=lambda x: x.score, reverse=True)
        return scored_candidates
    
    def save_to_database(self, search_request: SearchRequest, candidates: List[Candidate]) -> Dict[str, Any]:
        """Save search and candidates to Supabase database"""
        try:
            # Create search record
            search_data = {
                "client": search_request.client,
                "title": search_request.title,
                "seniority": search_request.seniority,
                "location": search_request.location,
                "must_have": search_request.must_have,
                "nice_to_have": search_request.nice_to_have,
                "notes": search_request.notes,
                "created_at": datetime.now().isoformat()
            }
            
            search_result = self.supabase.table("searches").insert(search_data).execute()
            search_id = search_result.data[0]["id"]
            
            # Save candidates
            candidate_data = []
            for candidate in candidates:
                candidate_data.append({
                    "search_id": search_id,
                    "name": candidate.name,
                    "linkedin_url": candidate.linkedin_url,
                    "location": candidate.location,
                    "skills": candidate.skills,
                    "job1": candidate.job1,
                    "score": int(round(candidate.score)),
                    "reason": candidate.reason,
                    "created_at": datetime.now().isoformat()
                })
            
            if candidate_data:
                self.supabase.table("candidates").insert(candidate_data).execute()
            
            return {
                "search_id": search_id,
                "candidates_count": len(candidates),
                "top_candidates": candidates[:10]  # Return top 10
            }
            
        except Exception as e:
            logger.error(f"Error saving to database: {e}")
            return {"error": str(e)}
    
    async def parse_pdf_brief(self, pdf_bytes: bytes) -> dict:
        """Parse PDF brief and extract search criteria"""
        try:
            pdf_file = io.BytesIO(pdf_bytes)
            pdf_reader = PyPDF2.PdfReader(pdf_file)

            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text()

            prompt = f"""Parse the following Executive Search Kickoff Brief and extract the structured search information.

{text}

Now extract the following fields in JSON format:

- `client_name`  
- `job_title`  
- 'seniority_level'
- `location`
- `target_companies` (as comma separated string)  
- `must_have_criteria` (as comma separated string)  
- `nice_to_have_criteria` (as comma separated string)  
- `notes`"""

            response = await self._call_openai(prompt)
            result = response
            return result

        except Exception as e:
            logger.error(f"Error parsing PDF: {e}")
            return {}
    
    def export_to_google_sheets(self, candidates: List[Candidate]) -> str:
        """Export candidates to Google Sheets (placeholder)"""
        # This would require Google Sheets API setup
        logger.info("Google Sheets export not implemented - would create spreadsheet here")
        return "https://docs.google.com/spreadsheets/d/placeholder"
    
    async def run_search(self, search_request: SearchRequest) -> Dict[str, Any]:
        """Main search execution function"""
        logger.info(f"Starting search for: {search_request.title}")
        
        try:
            # 1. Generate boolean query
            boolean_query = await self.generate_boolean_query(search_request)
            logger.info(f"Generated query: {boolean_query}")
            
            # 2. Search Google for LinkedIn profiles
            search_results = await self.search_with_fallback(boolean_query)
            logger.info(f"Found {len(search_results)} LinkedIn URLs")
            
            if not search_results:
                return {"error": "No LinkedIn profiles found"}
            
            # 3. Extract LinkedIn URLs
            linkedin_urls = [result["link"] for result in search_results]
            unique_urls = list(set(linkedin_urls))
            
            # 4. Scrape LinkedIn profiles
            logger.info(f"Scraping {len(unique_urls)} profiles...")
            raw_profiles = await self.scrape_linkedin_profiles(unique_urls)
            
            if not raw_profiles:
                return {"error": "Failed to scrape LinkedIn profiles"}
            
            # 5. Extract and structure profile data
            candidates = self.extract_profile_data(raw_profiles)
            logger.info(f"Extracted {len(candidates)} candidate profiles")
            
            # 6. Filter by recent employment
            recent_candidates = self.filter_recent_employment(candidates)
            logger.info(f"Filtered to {len(recent_candidates)} candidates with recent employment")
            
            # 7. Score candidates
            scored_candidates = await self.score_candidates(recent_candidates, boolean_query)
            logger.info(f"Scored {len(scored_candidates)} candidates")
            
            # 8. Save to database
            result = self.save_to_database(search_request, scored_candidates)
            
            return {
                "success": True,
                "search_query": boolean_query,
                "total_candidates": len(scored_candidates),
                "top_candidates": [
                    {
                        "name": c.name,
                        "linkedin_url": c.linkedin_url,
                        "score": c.score,
                        "reason": c.reason,
                        "location": c.location,
                        "recent_role": c.job1.split(" at ")[0] if " at " in c.job1 else c.job1[:50]
                    }
                    for c in scored_candidates[:10]
                ],
                **result
            }
            
        except Exception as e:
            logger.error(f"Search execution error: {e}")
            return {"error": str(e)}

    def run_search_pipeline(
        self,
        client_name,
        job_title,
        seniority_level,
        location,
        target_companies,
        must_have_criteria,
        nice_to_have_criteria,
        notes,
        recruiter
    ):
        urls = self.google_search(job_title)
        profiles = self.scrape_profiles(urls)
        ranked = self.score_candidates(profiles)
        return {
            "success": True,
            "search_query": job_title,
            "top_candidates": ranked,
            "total_candidates": len(ranked)
        }

# Flask API wrapper (optional)
from flask import Flask, request, jsonify
from flask_cors import CORS

def create_app(config: Config):
    app = Flask(__name__)
    CORS(app)
    
    search_system = LinkedInSearchSystem(config)
    
    @app.route('/search-candidates', methods=['POST'])
    def search_candidates():
        try:
            data = request.get_json()
            if not data:
                return jsonify({"error": "Missing JSON body"}), 400

            # Extract fields from JSON
            client = data.get('client', '')
            title = data.get('title', '')
            seniority = data.get('seniority', '')
            location = data.get('location', '')
            must_have = data.get('mustHave', '')
            nice_to_have = data.get('niceToHave', '')
            notes = data.get('notes', '')
            companies = data.get('companies', '')

            # Run the search pipeline
            # Note: run_search is async, so we must run it in the event loop
            result = asyncio.run(
                search_system.run_search_pipeline(
                    client=client,
                    title=title,
                    seniority=seniority,
                    location=location,
                    must_have=must_have,
                    nice_to_have=nice_to_have,
                    notes=notes,
                    target_companies=companies
                )
            )

            return jsonify(result), 200

        except Exception as e:
            logging.exception("Search execution error")
            return jsonify({"error": str(e)}), 500
    
    @app.route('/pdf-parse', methods=['POST'])
    def pdf_parse():
        try:
            if 'pdf' not in request.files:
                return jsonify({"error": "No PDF file provided"}), 400
            
            pdf_file = request.files['pdf']
            pdf_content = pdf_file.read()
            
            extracted_data = asyncio.run(search_system.parse_pdf_brief(pdf_content))
            return jsonify([
                {
                    "client_name": extracted_data.get("client_name", ""),
                    "job_title": extracted_data.get("job_title", ""),
                    "seniority": extracted_data.get("seniority", ""),
                    "target_companies": extracted_data.get("target_companies", []),
                    "location": extracted_data.get("location", ""),
                    "must_have_criteria": extracted_data.get("must_have_criteria", []),
                    "nice_to_have_criteria": extracted_data.get("nice_to_have_criteria", []),
                    "notes": extracted_data.get("notes", ""),
                    "recruiter": extracted_data.get("recruiter", "")
                }
            ])
            
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    
    return app

# Command line interface
async def main():
    """Command line interface for the search system"""
    config = Config()
    search_system = LinkedInSearchSystem(config)
    
    # Example search
    search_request = SearchRequest(
        client="Test Client",
        title="Chief Marketing Officer",
        seniority="Senior",
        location="New York",
        must_have="DTC marketing, brand building",
        nice_to_have="CPG experience",
        notes="Looking for VP+ level marketing leader"
    )
    
    result = await search_system.run_search(search_request)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    # Run as Flask app
    config = Config()
    app = create_app(config)
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=True)

    # Or run as command line
    # asyncio.run(main())