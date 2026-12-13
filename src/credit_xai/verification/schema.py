"""Validación de claves en objetos JSON."""


def unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Clave JSON duplicada: {key}")
        value[key] = item
    return value
