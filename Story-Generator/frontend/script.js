async function generateStory() {

    let prompt = document.getElementById("prompt").value;

    let length = document.getElementById("length").value;

    let loading = document.getElementById("loading");

    let story = document.getElementById("story");

    loading.style.display = "block";

    story.value = "";

    const response = await fetch("http://127.0.0.1:8000/generate", {

        method: "POST",

        headers: {
            "Content-Type": "application/json"
        },

        body: JSON.stringify({
            prompt: prompt,
            length: length
        })

    });

    const data = await response.json();

    story.value = data.story;

    loading.style.display = "none";
}