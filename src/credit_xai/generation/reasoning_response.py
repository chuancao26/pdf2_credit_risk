"""Adaptadores del formato nativo de razonamiento de los modelos del piloto."""


def split_thinking(text):
    reasoning, separator, final = text.strip().partition("</think>")
    if not separator:
        return "", ""
    return reasoning.removeprefix("<think>").strip(), final.strip()


class HarmonyChat:
    def __init__(self, effort):
        import openai_harmony as harmony

        self.harmony = harmony
        self.encoding = harmony.load_harmony_encoding(harmony.HarmonyEncodingName.HARMONY_GPT_OSS)
        self.system = harmony.SystemContent.new().with_reasoning_effort(
            harmony.ReasoningEffort[effort.upper()],
        )
        self.stop_tokens = self.encoding.stop_tokens_for_assistant_actions()

    def render(self, messages):
        h = self.harmony
        first, second = messages
        conversation = h.Conversation.from_messages([
            h.Message.from_role_and_content(h.Role.SYSTEM, self.system),
            h.Message.from_role_and_content(
                h.Role.DEVELOPER, h.DeveloperContent.new().with_instructions(first["content"]),
            ),
            h.Message.from_role_and_content(h.Role.USER, second["content"]),
        ])
        return self.encoding.render_conversation_for_completion(conversation, h.Role.ASSISTANT)

    def split(self, tokens):
        h = self.harmony
        try:
            parts = self.encoding.parse_messages_from_completion_tokens(tokens, role=h.Role.ASSISTANT)
        except h.HarmonyError as error:
            raise ValueError(str(error)) from error
        reasoning, final = [], []
        for message in parts:
            content = " ".join(part.text for part in message.content)
            if message.channel == "analysis":
                reasoning.append(content)
            elif message.channel == "final":
                final.append(content)
        if len(final) != 1:
            raise ValueError("Se espera un único mensaje final de Harmony")
        return "\n".join(reasoning).strip(), final[0].strip()
