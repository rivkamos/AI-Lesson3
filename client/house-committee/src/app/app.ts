import { Component, signal } from "@angular/core";
import { FormsModule } from "@angular/forms";

interface Resident {
  token: string;
  name: string;
  address: string;
}
interface Turn {
  question: string;
  answer?: string;
  sources?: string[];
}

@Component({
  selector: "app-root",
  imports: [FormsModule],
  templateUrl: "./app.html",
})
export class App {
  user = signal<Resident | null>(null);
  turns = signal<Turn[]>([]);
  busy = signal(false);
  error = signal("");
  username = "";
  password = "";
  draft = "";
  ideas = [
    "כמה משלמים לוועד?",
    "מתי יש ניקיון?",
    "יש חניה לאורחים?",
    "איך מדווחים על תקלה במעלית?",
  ];

  async post(path: string, data: object, token = "") {
    const response = await fetch("/api/" + path, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(token ? { Authorization: "Bearer " + token } : {}),
      },
      body: JSON.stringify(data),
      signal: AbortSignal.timeout(90000),
    });
    if (!response.ok) throw response.status;
    return response.json();
  }

  async login(username = this.username, password = this.password) {
    if (this.busy()) return;
    this.error.set("");
    this.busy.set(true);
    try {
      this.user.set(await this.post("login", { username, password }));
      this.username = "";
      this.password = "";
    } catch (code) {
      this.error.set(
        code === 401
          ? "שם המשתמש או הסיסמה שגויים"
          : "לא ניתן להתחבר כרגע. נסו שוב.",
      );
    } finally {
      this.busy.set(false);
    }
  }

  clear() {
    this.turns.set([]);
    this.error.set("");
    this.draft = "";
  }

  logout() {
    const token = this.user()?.token;
    this.user.set(null);
    this.clear();
    this.busy.set(false);
    if (token) void this.post("logout", {}, token).catch(() => {});
  }

  scroll() {
    setTimeout(
      () => document.querySelector("#latest")?.scrollIntoView({ block: "end" }),
      40,
    );
  }

  async ask(question = this.draft.trim()) {
    const user = this.user();
    if (!user || this.busy() || !question) return;
    this.busy.set(true);
    this.draft = "";
    const turn: Turn = { question };
    this.turns.update((list) => [...list, turn]);
    this.scroll();
    try {
      const result = await this.post("chat", { question }, user.token);
      if (user === this.user()) Object.assign(turn, result);
    } catch (code) {
      if (user !== this.user()) return;
      if (code === 401) {
        this.logout();
        this.error.set("תוקף החיבור פג. יש להתחבר מחדש.");
        return;
      }
      turn.answer = "לא ניתן לקבל תשובה כרגע. נסו שוב בעוד רגע.";
    } finally {
      if (user === this.user()) {
        this.turns.update((list) => [...list]);
        this.busy.set(false);
        this.scroll();
      }
    }
  }
}
