import unittest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.state import ResearchState
from src.graph.workflow import build_graph, critic_router


class TestWorkflowGraph(unittest.TestCase):
    def test_build_graph(self):
        graph = build_graph()
        self.assertIsNotNone(graph)
        # Check node presence in the compiled graph
        nodes = getattr(graph, "nodes", {})
        expected_nodes = ["cache_lookup", "planner", "searcher", "analyzer", "critic", "writer", "cache_save"]
        for node in expected_nodes:
            self.assertIn(node, nodes)

    def test_partial_pass_routes_to_writer(self):
        route = critic_router({
            "critic_status": "PARTIAL_PASS",
            "model_tier": "LOCAL",
            "iteration": 1,
            "max_iterations": 2,
            "escalated": False,
        })
        self.assertEqual(route, "writer")

    def test_infra_error_routes_to_writer_without_escalation(self):
        route = critic_router({
            "critic_status": "INFRA_ERROR",
            "model_tier": "LOCAL",
            "iteration": 1,
            "max_iterations": 2,
            "escalated": False,
        })
        self.assertEqual(route, "writer")

    def test_hard_fail_on_local_escalates(self):
        route = critic_router({
            "critic_status": "FAIL",
            "model_tier": "LOCAL",
            "iteration": 1,
            "max_iterations": 2,
            "escalated": False,
        })
        self.assertEqual(route, "escalate")

    def test_hard_fail_at_iteration_cap_goes_to_writer(self):
        route = critic_router({
            "critic_status": "FAIL",
            "model_tier": "CLOUD",
            "iteration": 2,
            "max_iterations": 2,
            "escalated": True,
        })
        self.assertEqual(route, "writer")

    def test_force_local_never_escalates_on_fail(self):
        route = critic_router({
            "critic_status": "FAIL",
            "model_tier": "LOCAL",
            "routing_mode": "force_local",
            "iteration": 1,
            "max_iterations": 2,
            "escalated": False,
        })
        self.assertEqual(route, "re_search_prep")

    def test_router_node_respects_force_modes(self):
        from src.routing.router import router_node

        res_local = router_node({
            "question": "Compare LoRA, QLoRA, and DoRA memory trade-offs and rank decomposition",
            "routing_mode": "force_local",
        })
        self.assertEqual(res_local["model_tier"], "LOCAL")

        res_cloud = router_node({
            "question": "What is LoRA?",
            "routing_mode": "force_cloud",
        })
        self.assertEqual(res_cloud["model_tier"], "CLOUD")


if __name__ == "__main__":
    unittest.main()

