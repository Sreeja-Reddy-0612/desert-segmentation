async function predict() {

    let file = document.getElementById("file").files[0]

    // show input preview
    document.getElementById("inputImg").src =
        URL.createObjectURL(file)

    let form = new FormData()
    form.append("image", file)

    let res = await fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        body: form
    })

    let blob = await res.blob()

    document.getElementById("outputImg").src =
        URL.createObjectURL(blob)
}
