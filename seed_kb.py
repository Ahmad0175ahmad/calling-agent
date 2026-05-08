# seed_kb.py  — run this ONCE before starting the server
from app.modules.knowledge_base import KnowledgeBase
from pathlib import Path

kb = KnowledgeBase()

# English docs
en_text = Path("knowledge_base_data/faq_english.txt").read_text(encoding="utf-8")
for block in en_text.strip().split("\n\n"):
    if block.strip():
        kb.add_document(block.strip(), {"language": "en"})
        print(f"✅ Added English block: {block[:50]}...")

# Urdu docs
ur_text = Path("knowledge_base_data/faq_urdu.txt").read_text(encoding="utf-8")
for block in ur_text.strip().split("\n\n"):
    if block.strip():
        kb.add_document(block.strip(), {"language": "ur"})
        print(f"✅ Added Urdu block: {block[:50]}...")

print("\n🎉 Knowledge base seeded successfully!")