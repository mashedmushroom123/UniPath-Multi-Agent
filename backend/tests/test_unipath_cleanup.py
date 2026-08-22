import os
import pathlib
import unittest

from agents.agent_orchestrator import AgentOrchestrator, AgentType
from core.intent_recognizer import IntentCategory
from core.skill_loader import SkillManager


class UniPathRuntimeCleanupTests(unittest.TestCase):
    def test_agent_types_are_unipath_only(self):
        self.assertEqual(
            {item.value for item in AgentType},
            {"planning", "school", "writing", "escalation"},
        )

    def test_intents_are_admission_only(self):
        values = {item.value for item in IntentCategory}
        forbidden = {
            "logistics", "refund", "invoice", "payment_issue",
            "technical_login", "technical_crash", "human_handoff",
        }
        self.assertTrue(forbidden.isdisjoint(values))

    def test_core_routes(self):
        routes = AgentOrchestrator._INTENT_ROUTING
        self.assertEqual(routes[IntentCategory.GREETING], AgentType.PLANNING)
        self.assertEqual(routes[IntentCategory.PROFILE_ASSESSMENT], AgentType.PLANNING)
        self.assertEqual(routes[IntentCategory.SCHOOL_SELECTION], AgentType.SCHOOL)
        self.assertEqual(routes[IntentCategory.PERSONAL_STATEMENT], AgentType.WRITING)
        self.assertNotIn("general", {item.value for item in routes.values()})

    def test_only_three_unipath_skills_load(self):
        skills_dir = pathlib.Path(__file__).resolve().parents[1] / "skills"
        manager = SkillManager(str(skills_dir))
        skills = manager.load()
        self.assertEqual(len(skills), 3)
        self.assertEqual(
            {agent for skill in skills for agent in skill.agents},
            {"planning", "school", "writing"},
        )
        self.assertEqual(manager.errors, [])


@unittest.skipUnless(
    os.getenv("RUN_CHROMA_INTEGRATION_TESTS", "").lower() == "true",
    "仅在显式启用时连接本地 UniPath Chroma",
)
class UniPathChromaCleanupIntegrationTests(unittest.TestCase):
    def test_removed_collection_is_absent(self):
        import chromadb

        path = os.getenv("CHROMA_PERSIST_DIRECTORY", "/app/data/chroma")
        client = chromadb.PersistentClient(path=path)
        self.assertNotIn("knowledge_base", {item.name for item in client.list_collections()})

    def test_admission_collection_is_preserved(self):
        import chromadb

        client = chromadb.HttpClient(
            host=os.getenv("CHROMA_HOST", "chromadb"),
            port=int(os.getenv("CHROMA_PORT", "8000")),
        )
        collection = client.get_collection("admission_knowledge")
        self.assertGreaterEqual(collection.count(), 20)


if __name__ == "__main__":
    unittest.main()
