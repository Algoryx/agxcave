from agxcave.agxtasks import get_registered_task_ids


def main():
    print("\nRegistered AGX Cave tasks:\n")
    for key in sorted(get_registered_task_ids()):
        print(f"  - {key}")


if __name__ == "__main__":
    main()
