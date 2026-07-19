from agent.memory import ConversationMemory


def test_tool_result_is_recorded_without_losing_conversation_order():
    memory = ConversationMemory(max_turns=2)
    memory.add_user("hello")
    memory.add_assistant("hi")
    memory.add_tool_result("calculator_tool", "7")
    history = memory.get_full_history()
    assert [message["role"] for message in history] == ["user", "assistant", "assistant"]
    assert "calculator_tool" in history[-1]["content"]
