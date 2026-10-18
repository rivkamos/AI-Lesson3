import { HttpClient, HttpEvent } from "@angular/common/http";
import { inject, Injectable } from "@angular/core";
import { Observable } from "rxjs";

export interface UploadResult {
  success: boolean;
  filename: string;
  chunks: number;
}

@Injectable({
  providedIn: 'root'
})
export class DocumentsService {

  private readonly http = inject(HttpClient);
  private readonly baseUrl = 'http://localhost:8000/api/documents';

  upload(file: File): Observable<HttpEvent<UploadResult>> {

    const formData = new FormData();

    formData.append('file', file);

    return this.http.post<UploadResult>(
      `${this.baseUrl}/upload`,
      formData,
      { reportProgress: true, observe: 'events' }
    );
  }

  list(): Observable<string[]> {
    return this.http.get<string[]>(this.baseUrl);
  }
}