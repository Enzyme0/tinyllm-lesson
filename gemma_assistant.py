# === Chat with Gemma ===
# Add your own commands at the bottom!

from mlx_lm import load, stream_generate

print("loading gemma...")
model, tokenizer = load("mlx-community/gemma-4-e2b-it-4bit")

# tell gemma what commands it can use
system_prompt = """You are a helpful robot. You can do things by writing commands in your reply.
For example, to make a file, write:
makefile("notes.txt", "hello!")
"""

history = [{"role": "system", "content": system_prompt}]

while True:
    you = input("\nyou: ")

    # send the message and print the reply as it comes in, piece by piece
    history.append({"role": "user", "content": you})
    prompt = tokenizer.apply_chat_template(history, add_generation_prompt=True, tokenize=False)
    print("bot: ", end="", flush=True)
    reply = ""
    for piece in stream_generate(model, tokenizer, prompt=prompt, max_tokens=400):
        print(piece.text, end="", flush=True)
        reply += piece.text
    print()
    history.append({"role": "assistant", "content": reply})

    # gemma "thinks" before answering. we only look at the answer part for commands.
    answer = reply.split("<channel|>")[-1]


    # ===== YOUR COMMANDS GO HERE =====
    # write simple 'if' statements to check what the bot said, then do something.

    if "makefile(" in answer:
        # grab what's between the parentheses
        inside = answer.split("makefile(")[1].split(")")[0]
        # inside looks like:  "notes.txt", "hello!"
        parts = inside.split(",", 1)
        path = parts[0].strip().strip('"').strip("'")
        content = parts[1].strip().strip('"').strip("'")
        # write the file
        f = open(path, "w")
        f.write(content)
        f.close()
        print("-> made file:", path)

    # try adding your own!
    # if "say_hi(" in answer:
    #     print("hi there!")
