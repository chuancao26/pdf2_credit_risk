"""Separa el razonamiento etiquetado de la narrativa del Explicador."""


def split_thinking(text):
    if not isinstance(text, str):
        raise ValueError("La salida del Explicador debe ser texto")
    text = text.strip()
    reasoning, separator, final = text.partition("</think>")
    if not separator:
        if text.startswith("<think>"):
            raise ValueError("Bloque <think> sin cierre")
        return "", text
    return reasoning.removeprefix("<think>").strip(), final.strip()
