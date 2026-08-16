import numpy as np
import os

DB_PATH = "database.npy"

# -------------------------------
# LOAD DATABASE
# -------------------------------
if not os.path.exists(DB_PATH):
    print("ERROR: database.npy not found!")
    exit()

database = list(np.load(DB_PATH, allow_pickle=True))

if len(database) == 0:
    print("Database is empty. Nothing to manage.")
    exit()

# -------------------------------
# MAIN MENU
# -------------------------------
while True:

    print("\n==============================")
    print("       DATABASE MANAGER       ")
    print("==============================")
    print(f"Total people enrolled: {len(database)}")
    print("------------------------------")

    # list everyone
    for i, person in enumerate(database):
        print(f"  {i + 1}. {person['name']}  ({len(person['embeddings'])} photo(s))")

    print("------------------------------")
    print("  D — Delete a person")
    print("  C — Clear entire database")
    print("  Q — Quit")
    print("==============================")

    choice = input("\nEnter choice: ").strip().upper()

    # -----------------------------------------------
    # DELETE ONE PERSON
    # -----------------------------------------------
    if choice == "D":
        print("\nEnter the number of the person to delete:")
        try:
            num = int(input("Number: ").strip())
            if num < 1 or num > len(database):
                print("Invalid number. Try again.")
                continue

            person = database[num - 1]
            confirm = input(f"Are you sure you want to delete '{person['name']}'? (yes/no): ").strip().lower()

            if confirm == "yes":
                removed = database.pop(num - 1)
                np.save(DB_PATH, database)
                print(f"'{removed['name']}' deleted and database saved.")
            else:
                print("Cancelled.")

        except ValueError:
            print("Please enter a valid number.")

    # -----------------------------------------------
    # CLEAR ENTIRE DATABASE
    # -----------------------------------------------
    elif choice == "C":
        confirm = input("Are you sure you want to DELETE EVERYONE? This cannot be undone. (yes/no): ").strip().lower()
        if confirm == "yes":
            database = []
            np.save(DB_PATH, database)
            print("Database cleared.")
            break
        else:
            print("Cancelled.")

    # -----------------------------------------------
    # QUIT
    # -----------------------------------------------
    elif choice == "Q":
        print("Exiting. No changes made.")
        break

    else:
        print("Invalid choice. Enter D, C, or Q.")