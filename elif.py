total_fee = 100000
amount_paid = float(input("Enter the  amount to be paid: "))
percentage_paid = (amount_paid / total_fee) * 100

if amount_paid >= total_fee:
    status = "CLEARED"
elif percentage_paid >= 75:
    status = "SUBSTANTIAL PAYMENT"
elif percentage_paid >= 50:
    status = "PARTIAL PAYMENT"
else:
    status = "LOW PAYMENT"

print(status)