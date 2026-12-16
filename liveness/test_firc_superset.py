"""S2+ = baseline + more: the baseline post-turn PAD window (Firc, T167) also gates S2+."""
import unittest

from live_research_e2e_auth import AttemptState, E2EDecision, _mark_session_final_decision


def _attempt(state: str, *, shadow: bool = True) -> AttemptState:
    a = AttemptState(auth_mode="random")
    a.rules_shadow = shadow
    a.rules_set = "plus"
    a.post_challenge1 = True
    a.verdict_b2 = "DENY" if state != "REAL" else "ACCEPT"
    a.verdict_b2_reason = "b2_post_c1_pad_spoof" if state != "REAL" else "b2_post_c1_pad_real"
    a.firc_post_turn_state = state
    a.last_decision = E2EDecision.ACCEPT
    a.last_reason = "post_c1_pad_real_and_match"
    return a


class FircSupersetTest(unittest.TestCase):
    def test_plus_denied_when_post_turn_window_spoof(self) -> None:
        a = _attempt("SPOOF")
        _mark_session_final_decision(a)
        self.assertEqual(a.verdict_plus, "DENY")
        self.assertEqual(a.verdict_plus_reason, "post_turn_pad_firc_spoof")

    def test_plus_denied_without_shadow(self) -> None:
        a = _attempt("INVALID", shadow=False)
        _mark_session_final_decision(a)
        self.assertEqual(a.last_reason, "post_turn_pad_firc_invalid")

    def test_plus_kept_when_post_turn_window_real(self) -> None:
        a = _attempt("REAL")
        _mark_session_final_decision(a)
        self.assertEqual(a.verdict_plus, "ACCEPT")


if __name__ == "__main__":
    unittest.main()
