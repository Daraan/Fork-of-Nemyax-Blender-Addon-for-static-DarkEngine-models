def register():
    import wheel_smoke

    print(f"[wheel_smoke_ext] register: wheel_smoke {wheel_smoke.version()} from {wheel_smoke.__file__}")


def unregister():
    pass
