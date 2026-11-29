counter = 1
while counter <= 5:
    print(counter)
    # BUG: counter is never changed
    counter += 1