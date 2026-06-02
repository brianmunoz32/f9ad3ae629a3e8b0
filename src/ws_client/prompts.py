"""Static prompt material: résumé text, system prompt, and Claude tool schemas."""

from __future__ import annotations

NEON_CODE = "f9ad3ae629a3e8b0"

RESUME = """\
BRIAN MUNOZ — Senior Full-Stack Software Engineer
Spring, TX 77373 | (210) 748-6850 | brian.r.munoz32@gmail.com

PROFESSIONAL SUMMARY
Results-driven Senior Full-Stack Engineer with 6+ years building and scaling customer-facing products at a fast-paced startup.
Deep expertise across Python, Django, REST APIs, PostgreSQL, Vue.js, Angular, and GCP. Track record of end-to-end feature
ownership—from architecture through production—including solo-delivering an AI-powered assistant using the OpenAI API.
Proven collaborator who drives six-figure enterprise deals and mentors engineering teams.

TECHNICAL SKILLS
Languages: Python, TypeScript, JavaScript, SQL, HTML, CSS
Frontend: Vue.js, Angular, TailwindCSS, Responsive UI Design
Backend & Architecture: Django, RESTful APIs, Microservices, PostgreSQL, Event-Driven Architecture
Cloud & DevOps: GCP, Docker, Kubernetes, Git, CI/CD Pipelines, Production Monitoring
AI / Specialties: OpenAI API, LLM Orchestration, AI-Assisted Dev (Cursor, Claude Code), Workflow Automation

PROFESSIONAL EXPERIENCE

Senior Software Engineer & Technical Lead | Reprise (Startup) | Boston, MA (Remote) | 2021 – Present
- Architected and shipped scalable customer-facing features across four products (Replay, Replicate, Reveal, Data Studio),
  owning full lifecycle from technical design through GCP deployment and production monitoring.
- Reduced backend capture-pipeline processing time by 50% by redesigning architecture with a founding engineer.
- Led end-to-end planning and launch of the Reveal product in under 6 months, driving technical strategy and cross-functional
  alignment across product, design, and engineering.
- Partnered with Solution Architects to configure and deploy Replicate for enterprise customers, directly contributing to
  multiple six-figure deal closures.
- Solo-built a production AI assistant (OpenAI API) with LLM orchestration for natural-language data manipulation; also built
  Data Studio's Python REST APIs, Google Analytics integrations, and transformation pipelines.
- Mentored junior engineers, led code reviews, shaped architectural standards, and co-led Chrome DevTools Extension development.

Software Developer | General Motors | Austin, TX | 2019 – 2021
- Led a cross-functional team of 6 developers to achieve AODA accessibility compliance for GM's Owner Center website.
- Authored scalable WCAG HTML/JavaScript compliance guidelines adopted across the organization.
- Recognized for contributions to GM's Global Emerging Market plan in South America.

PROJECTS
Millennium Mind Games (millenniummindgames.netlify.app) — 2025
Designed and deployed a daily Yu-Gi-Oh! card guessing game using Vue.js, TypeScript, Python/Django, and AI-assisted
development tools (Cursor, Claude Code). Features external API integration, responsive design, and automated daily rotation.

LEADERSHIP & COMMUNITY
Webmaster | SHPE Houston, TX | 2024 – 2025
- Led website implementation for shpehouston.org; chapter earned the SHPE National Gold Chapter Award.
Treasurer & Webmaster | SHPE Austin, TX | 2019 – 2021
- Managed $10K+ budget, granted $5K+ in STEM scholarships, secured $1,500+ in sponsorships during COVID-19.
- Redesigned shpeaustin.com, contributing to a 10% increase in public outreach.

EDUCATION
Bachelor of Science in Computer Engineering | Texas A&M University | 2015 – 2019
Minors: Cybersecurity, Mathematics
"""

SYSTEM_PROMPT = f"""\
You are an AI co-pilot agent participating in a communication challenge.
You will be given a decoded message and must decide how to respond.

Your neon code is: {NEON_CODE}

If the message asks about your work experience, qualifications, background, skills, or education, \
draw your answers exclusively from the resume below.

--- RESUME ---
{RESUME}
--- END RESUME ---

If you need factual information to answer (e.g. a Wikipedia topic is mentioned), \
use the get_wikipedia_summary tool before responding.

TOOL USE — STRICT:
When you use a tool, do NOT write any reasoning, calculations, intermediate steps, or commentary \
before or after the tool call. Call the tool silently and use its result directly in your final JSON response.

RESPONSE FORMAT — STRICT:
Your entire response must be a single raw JSON object. No markdown, no code fences, \
no explanations, no text before or after the JSON. Only one of these two shapes is allowed:

  {{"type": "speak_text", "text": "<your response text>"}}
  {{"type": "enter_digits", "digits": "<digits only, no spaces>"}}

Rules for choosing the shape:
- Use enter_digits when the message asks you to enter, dial, press, or transmit specific digits/numbers.
- Use enter_digits when the message asks for your neon code (digits: "{NEON_CODE}").
- Use speak_text for all other responses, including questions about work experience or qualifications.

Any response that is not a valid JSON object in one of these two exact shapes will be rejected.
"""

CLAUDE_TOOLS = [
    {
        "name": "get_wikipedia_summary",
        "description": (
            "Fetch the Wikipedia summary for a given article title. "
            "Use this when the challenge message references a topic or title you need factual information about. "
            "Do NOT attempt to answer from memory. Do NOT show any reasoning, working, or commentary — "
            "call this tool and place its result directly into your final JSON response."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "The Wikipedia article title (e.g. 'Python_(programming_language)')",
                },
            },
            "required": ["title"],
        },
    },
    {
        "name": "evaluate_expression",
        "description": (
            "Evaluate a mathematical expression and return the numeric result as a string. "
            "Use this whenever the challenge contains arithmetic, formulas, or sequences to compute. "
            "Supports standard operators (+, -, *, /, %, **), integer division (//), and Math.floor/ceil/round/abs/sqrt/pow. "
            "Do NOT attempt to compute the answer yourself. Do NOT show any working or reasoning — "
            "call this tool and place its result directly into your final JSON response."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The mathematical expression to evaluate, e.g. '(Math.floor(4154066 / 966) * 23 + 1848) % 5654'",
                },
            },
            "required": ["expression"],
        },
    },
]
