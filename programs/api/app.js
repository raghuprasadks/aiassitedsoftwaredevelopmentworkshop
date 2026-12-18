const taskList = document.querySelector("#task-list");
const statusMessage = document.querySelector("#status");
const taskCount = document.querySelector("#task-count");

function createTask(post) {
  const item = document.createElement("li");
  item.className = "task-item";

  const checkbox = document.createElement("input");
  checkbox.className = "task-checkbox";
  checkbox.type = "checkbox";
  checkbox.setAttribute("aria-label", `Mark "${post.title}" complete`);
  checkbox.addEventListener("change", () => {
    item.classList.toggle("is-complete", checkbox.checked);
  });

  const copy = document.createElement("div");
  copy.className = "task-copy";

  const title = document.createElement("h3");
  title.className = "task-title";
  title.textContent = post.title;

  const description = document.createElement("p");
  description.className = "task-description";
  description.textContent = post.body;

  copy.append(title, description);
  item.append(checkbox, copy);
  return item;
}

function loadTasks() {
  const request = new XMLHttpRequest();
  request.open("GET", "https://jsonplaceholder.typicode.com/posts");
  request.responseType = "json";

  request.addEventListener("load", () => {
    if (request.status < 200 || request.status >= 300) {
      statusMessage.textContent = `Could not load tasks (HTTP ${request.status}). Please try again later.`;
      statusMessage.classList.add("error");
      taskCount.textContent = "Tasks unavailable";
      return;
    }

    if (!Array.isArray(request.response)) {
      statusMessage.textContent = "The task service returned an unexpected response.";
      statusMessage.classList.add("error");
      taskCount.textContent = "Tasks unavailable";
      return;
    }

    const posts = request.response;
    taskList.replaceChildren(...posts.map(createTask));
    statusMessage.textContent = posts.length ? "" : "No tasks found.";
    taskCount.textContent = `${posts.length} ${posts.length === 1 ? "task" : "tasks"}`;
  });

  request.addEventListener("error", () => {
    statusMessage.textContent = "Unable to connect. Check your internet connection and try again.";
    statusMessage.classList.add("error");
    taskCount.textContent = "Tasks unavailable";
  });

  request.send();
}

loadTasks();
