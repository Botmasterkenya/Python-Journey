registered = False
fee_balance = 0

if registered:
    if fee_balance <= 0:
        print("Eligible for clearance processing.")
    else:
        print("Registration valid, but fee balance remains.")
else:
    print("Registration must be completed first.")