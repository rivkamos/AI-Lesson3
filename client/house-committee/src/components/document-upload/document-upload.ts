import { Component, inject, OnInit, signal } from '@angular/core';
import { HttpErrorResponse, HttpEventType } from '@angular/common/http';
import { MatIconModule } from '@angular/material/icon';
import { MatProgressBarModule } from '@angular/material/progress-bar';
import { DocumentsService } from '../../services/document.service';

@Component({
  selector: 'app-document-upload',
  imports: [MatIconModule, MatProgressBarModule],
  templateUrl: './document-upload.html',
  styleUrl: './document-upload.css',
})
export class DocumentUpload implements OnInit {
  private documentsService = inject(DocumentsService);

  documents = signal<string[]>([]);
  uploading = signal(false);
  progress = signal(0);
  processing = signal(false);
  message = signal('');
  isError = signal(false);

  ngOnInit() {
    this.loadDocuments();
  }

  loadDocuments() {
    this.documentsService.list().subscribe({
      next: docs => this.documents.set(docs),
      error: () => this.showMessage('לא ניתן לטעון את רשימת המסמכים', true),
    });
  }

  upload(event: Event) {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];

    if (!file) return;

    this.uploading.set(true);
    this.progress.set(0);
    this.processing.set(false);
    this.message.set('');

    this.documentsService.upload(file).subscribe({
      next: e => {
        if (e.type === HttpEventType.UploadProgress && e.total) {
          this.progress.set(Math.round((100 * e.loaded) / e.total));
          // File is sent; now the server extracts text, creates embeddings and indexes it
          this.processing.set(e.loaded === e.total);
        } else if (e.type === HttpEventType.Response) {
          this.uploading.set(false);
          this.showMessage(`"${e.body?.filename}" הועלה ואונדקס (${e.body?.chunks} קטעים). אפשר לשאול עליו ב-AI.`, false);
          this.loadDocuments();
        }
      },
      error: (err: HttpErrorResponse) => {
        this.uploading.set(false);
        this.showMessage(err.error?.detail ?? 'ההעלאה נכשלה', true);
      },
    });

    input.value = '';
  }

  private showMessage(text: string, isError: boolean) {
    this.message.set(text);
    this.isError.set(isError);
  }
}